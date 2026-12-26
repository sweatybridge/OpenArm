"""VLM chat sidebar SSE proxy, leaked tool-call recovery, and repetition-loop detection."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time

from aiohttp import web

from aiohttp import ClientTimeout
import codecs
import vlm_boundary

from .common import (
    AGENT_MAX_MESSAGES,
    trace_event,
)


def models_url(llm_url):
    """The OpenAI-compatible model list for a chat-completions URL."""
    url = str(llm_url or "").rstrip("/")
    if url.endswith("/v1/chat/completions"):
        return url[:-len("/chat/completions")] + "/models"
    if "/v1/" in url:
        return url.split("/v1/", 1)[0] + "/v1/models"
    return url + "/v1/models"


async def ensure_llm_context(app):
    """Read the loaded model's configured context from /v1/models, once.

    llama.cpp exposes both `context_length` (the model's native maximum) and
    `meta.n_ctx` (the context this server allocated). The latter is the useful
    number: 262144 native does not mean 262144 is available. Other servers may
    expose neither, in which case `REBOT_LLM_CONTEXT_TOKENS` is the fallback.
    """
    if not app.get("llm_url"):
        return app["llm_context"]
    info = app["llm_context"]
    if info.get("tokens"):
        return info
    now = time.time()
    if info.get("checked_at") and now - info["checked_at"] < 60:
        return info
    lock = app.get("llm_context_lock")
    if lock is None:
        lock = asyncio.Lock()
        app["llm_context_lock"] = lock
    async with lock:
        info = app["llm_context"]
        if info.get("tokens"):
            return info
        now = time.time()
        if info.get("checked_at") and now - info["checked_at"] < 60:
            return info
        headers = {}
        if app.get("llm_token"):
            headers["Authorization"] = "Bearer " + app["llm_token"]
        info = {"tokens": 0, "source": "", "error": "", "checked_at": now}
        try:
            async with app["client"].get(models_url(app["llm_url"]), headers=headers,
                                         timeout=ClientTimeout(total=2)) as answer:
                if answer.status != 200:
                    info["error"] = "the model list answered %d" % answer.status
                else:
                    data = await answer.json()
                    entries = data.get("data") if isinstance(data, dict) else None
                    entry = next((item for item in (entries or [])
                                  if item.get("id") == app["llm_model"]), None)
                    if not isinstance(entry, dict):
                        info["error"] = "the model list has no entry for %s" % app["llm_model"]
                    else:
                        meta = entry.get("meta") or {}
                        configured = int(meta.get("n_ctx") or 0)
                        native = int(entry.get("max_model_len")
                                     or entry.get("context_length") or 0)
                        if configured:
                            info.update(tokens=configured, source="meta.n_ctx")
                        elif native:
                            info.update(tokens=native,
                                        source=("max_model_len"
                                                if entry.get("max_model_len")
                                                else "context_length"))
                        else:
                            info["error"] = "the model entry has no context length"
        except Exception as exc:  # noqa: BLE001 - a probe must not break health
            info["error"] = str(exc)
        app["llm_context"] = info
        store = app.get("pg_store")
        if store is not None:
            try:
                await asyncio.to_thread(store.set_kv, "llm_context", info)
            except Exception as exc:  # noqa: BLE001
                logging.warning("llm_context persist failed: %s", exc)
        if info["tokens"]:
            logging.info("agent context: %d tokens (%s)", info["tokens"], info["source"])
        else:
            logging.warning("agent context probe failed: %s", info["error"])
        return info


def _agent_text(value):
    """A message field as text: some servers send content parts, not a string."""
    if isinstance(value, list):
        return "".join(part.get("text", "") for part in value if isinstance(part, dict))
    return str(value or "")


def _agent_reasoning(message):
    """The chain of thought under any of the names OpenAI-compatible servers use."""
    return _agent_text(message.get("reasoning_content") or message.get("reasoning")
                       or message.get("thinking") or "")


def _agent_tool_calls(raw):
    """Normalize tool calls to the shape the page already assembles."""
    calls = []
    for index, call in enumerate(raw or []):
        if not isinstance(call, dict):
            continue
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {}, ensure_ascii=False)
        calls.append({
            "id": call.get("id") or "",
            "type": call.get("type") or "function",
            "function": {
                "name": str(function.get("name") or ""),
                "arguments": arguments,
            },
        })
    return calls


def _agent_message(data):
    """The assistant message and usage from a non-streamed completion."""
    choices = data.get("choices") or [{}]
    message = (choices[0] or {}).get("message") or {}
    return {
        "role": "assistant",
        "content": _agent_text(message.get("content")),
        "tool_calls": _agent_tool_calls(message.get("tool_calls") or []),
        "reasoning": _agent_reasoning(message),
    }, data.get("usage") or {}


def _parse_json_lenient(raw):
    """Parse a JSON object from a tool call, tolerating common quantized quirks.

    Handles double-encoded JSON strings ('"{\\"u\\": 400}"') and trailing commas
    before '}' or ']'. Returns (dict, canonical_json_str) or (None, None).
    """
    if raw is None or raw == "":
        return {}, "{}"
    if isinstance(raw, dict):
        return raw, json.dumps(raw, ensure_ascii=False)
    text = str(raw).strip()
    if not text:
        return {}, "{}"
    for candidate in (text, re.sub(r",\s*([}\]])", r"\1", text)):
        try:
            value = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(value, str):
            inner = value.strip()
            for inner_cand in (inner, re.sub(r",\s*([}\]])", r"\1", inner)):
                try:
                    value = json.loads(inner_cand)
                    break
                except (TypeError, ValueError):
                    pass
        if isinstance(value, dict):
            return value, json.dumps(value, ensure_ascii=False)
    return None, None


_LEAKED_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL | re.IGNORECASE)


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_leaked_tool_calls(content, allowed_names):
    """Recover tool calls dumped into plain content when llama.cpp fails to parse them.

    Quantized models occasionally emit slightly malformed <tool_call>{...} tags
    or fenced JSON blocks that bypass the server's parser. Only recovers objects
    whose `name` matches an explicitly declared tool in this request.
    """
    if not content or not allowed_names:
        return [], content
    found = []
    cleaned = content

    def _try_parse_call(blob):
        parsed, _ = _parse_json_lenient(blob)
        if not isinstance(parsed, dict):
            return None
        name = str(parsed.get("name") or "").strip()
        if name.startswith("functions."):
            name = name[len("functions."):]
        if name not in allowed_names:
            return None
        raw_args = parsed.get("arguments")
        if raw_args is None:
            raw_args = parsed.get("parameters") or {}
        args_dict, canonical = _parse_json_lenient(raw_args)
        if args_dict is None:
            return None
        return {
            "id": "recovered_%d" % len(found),
            "type": "function",
            "function": {"name": name, "arguments": canonical},
        }

    # 1. Explicit <tool_call>...</tool_call> (or unclosed <tool_call>{...})
    matches = list(_LEAKED_TOOL_TAG_RE.finditer(cleaned))
    if matches:
        kept = []
        last = 0
        for match in matches:
            call = _try_parse_call(match.group(1))
            if call is not None:
                found.append(call)
                kept.append(cleaned[last:match.start()])
                last = match.end()
        if found:
            kept.append(cleaned[last:])
            return found, "".join(kept).strip()

    # 2. Markdown-fenced ```json {"name": ..., "arguments": ...} ```
    fenced = list(_FENCED_JSON_RE.finditer(cleaned))
    if fenced:
        kept = []
        last = 0
        for match in fenced:
            call = _try_parse_call(match.group(1))
            if call is not None:
                found.append(call)
                kept.append(cleaned[last:match.start()])
                last = match.end()
        if found:
            kept.append(cleaned[last:])
            return found, "".join(kept).strip()

    # 3. Bare JSON object as the entire content (common with Q4 drift)
    stripped = cleaned.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        call = _try_parse_call(stripped)
        if call is not None:
            found.append(call)
            return found, ""

    return [], content


def _detect_repetition_loop(text):
    """Detect degenerate token/phrase repetition loops in streamed reasoning."""
    if len(text) < 600:
        return False
    tail = text[-900:]
    # Check 4+ consecutive repeats of a 20..160 char phrase at the tail.
    for span in range(20, 161):
        if len(tail) < span * 4:
            break
        unit = tail[-span:]
        if not unit.strip():
            continue
        if tail.endswith(unit * 4):
            return True
    # Also check repeated identical non-empty lines in the last 10 lines.
    lines = [line.strip() for line in tail.splitlines() if len(line.strip()) >= 16]
    if len(lines) >= 6:
        recent = lines[-10:]
        last_line = recent[-1]
        if recent.count(last_line) >= 5:
            return True
    return False


def _is_context_overflow_error(status, text):
    """Recognize llama.cpp / OpenAI context-window overflow responses."""
    if status not in (400, 413, 422):
        return False
    low = str(text or "").lower()
    return any(needle in low for needle in (
        "exceeds the available context",
        "context_length_exceeded",
        "context size",
        "maximum context length",
        "n_ctx",
        "prompt is too long",
    ))


def _agent_tool_error(message, finish_reason=""):
    """Why this turn's tool calls must not be executed, or '' when they are sane.

    A cut-off tool call is worse than a failed one: the malformed assistant
    message cannot be sent back on the next turn (the model server rejects it),
    and a complete-looking but truncated argument object can move the arm to the
    wrong pixel. Refuse the turn instead.
    """
    calls = message.get("tool_calls") or []
    if not calls:
        return ""
    if str(finish_reason) == "length":
        return ("the model's tool call was cut off by the token limit; nothing was run. "
                "Raise REBOT_LLM_MAX_TOKENS or ask for one short tool call.")
    for call in calls:
        fn = call.get("function") or {}
        arguments = fn.get("arguments")
        if arguments is None or arguments == "":
            continue
        parsed, canonical = _parse_json_lenient(arguments)
        if parsed is None:
            # Distinguish invalid JSON vs valid non-object JSON.
            try:
                value = json.loads(arguments)
            except (TypeError, ValueError):
                return ("the model produced a tool call whose arguments are not valid JSON "
                        "(%s); nothing was run. Retry, or raise REBOT_LLM_MAX_TOKENS."
                        % str(arguments)[:80])
            if not isinstance(value, dict):
                return ("the model produced a tool call whose arguments are not a JSON object "
                        "(%s); nothing was run." % str(arguments)[:80])
        elif canonical != arguments:
            fn["arguments"] = canonical
    return ""


def _tools_sha256(tools):
    """Pin the tool contract: a replay against a changed page is flagged (§8.3)."""
    if not tools:
        return None
    return hashlib.sha256(json.dumps(tools, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def _sse(event, data):
    """One Server-Sent Event frame, as bytes."""
    return ("event: %s\ndata: %s\n\n"
            % (event, json.dumps(data, ensure_ascii=False))).encode("utf-8")


def _merge_tool_delta(calls, parts):
    """Accumulate streamed tool-call fragments by index.

    OpenAI sends `function.arguments` in pieces; a tool must not run until the
    stream has finished and those pieces form valid JSON. Handles servers that
    omit `index` on subsequent tool calls by allocating a new slot on id change.
    """
    for part in parts or []:
        if not isinstance(part, dict):
            continue
        raw_index = part.get("index")
        if raw_index is None:
            part_id = str(part.get("id") or "")
            if part_id and calls:
                matched = next((idx for idx, s in calls.items() if s.get("id") == part_id), None)
                index = matched if matched is not None else (max(calls) + 1)
            else:
                index = max(calls) if calls else 0
        else:
            try:
                index = int(raw_index)
            except (TypeError, ValueError):
                index = 0
        slot = calls.setdefault(index, {
            "id": "", "type": "function",
            "function": {"name": "", "arguments": ""},
        })
        if part.get("id"):
            slot["id"] = str(part["id"])
        if part.get("type"):
            slot["type"] = str(part["type"])
        function = part.get("function") or {}
        name = function.get("name")
        if name and not slot["function"]["name"]:
            slot["function"]["name"] = str(name)
        arguments = function.get("arguments")
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False)
        if arguments:
            slot["function"]["arguments"] += str(arguments)


def _sse_payload(frame):
    """The `data:` payload of one SSE frame, or None for comments/keepalives."""
    lines = []
    for line in frame.split("\n"):
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            lines.append(line[5:].lstrip(" "))
    return "\n".join(lines) if lines else None


async def _relay_sse(request, upstream, on_turn=None, allowed_tools=None):
    """Relay one model turn as normalized SSE events.

    The browser sees `reasoning` and `content` deltas as they arrive, then one
    `done` with the complete assistant message. Tool-call fragments are assembled
    here so the page never parses a half-written argument string.

    `on_turn` (optional) receives the assembled turn -- or the error -- so the
    recorder sees exactly what the page saw. It is awaited after the event is
    sent and guarded: tracing must not change the stream (§8.4).
    """
    async def note(payload):
        if on_turn is None:
            return
        try:
            await on_turn(payload)
        except Exception as exc:  # noqa: BLE001 - the stream outranks the trace
            logging.warning("agent turn trace failed: %s", exc)

    response = web.StreamResponse(status=200, headers={
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    })
    try:
        response.enable_compression(False)
    except AttributeError:
        pass
    await response.prepare(request)

    async def send(event, data):
        await response.write(_sse(event, data))

    content_parts = []
    reasoning_parts = []
    reasoning_len = 0
    next_rep_check = 600
    loop_aborted = False
    tool_calls = {}
    finish_reason = ""
    usage = {}
    finished = False
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    buffer = ""

    try:
        async for chunk in upstream.content.iter_any():
            buffer += decoder.decode(chunk)
            buffer = buffer.replace("\r\n", "\n")
            frames = buffer.split("\n\n")
            buffer = frames.pop()
            for frame in frames:
                payload = _sse_payload(frame)
                if payload is None:
                    continue
                if payload.strip() == "[DONE]":
                    finished = True
                    buffer = ""
                    break
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if data.get("error"):
                    raise RuntimeError(str(data["error"]))
                if data.get("usage"):
                    usage = data["usage"]
                for choice in data.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                    delta = choice.get("delta") or choice.get("message") or {}
                    reasoning = _agent_reasoning(delta)
                    if reasoning:
                        reasoning_parts.append(reasoning)
                        reasoning_len += len(reasoning)
                        await send("reasoning", {"text": reasoning})
                        if reasoning_len >= next_rep_check:
                            next_rep_check = reasoning_len + 200
                            if _detect_repetition_loop("".join(reasoning_parts)):
                                loop_aborted = True
                                break
                    content = _agent_text(delta.get("content"))
                    if content:
                        content_parts.append(content)
                        await send("content", {"text": content})
                    _merge_tool_delta(tool_calls, delta.get("tool_calls"))
                if loop_aborted:
                    break
            if finished or loop_aborted:
                break
        if loop_aborted:
            err = "the model entered a repetition loop while reasoning"
            logging.warning("agent stream aborted: %s (%d reasoning chars)", err, reasoning_len)
            await send("error", {"error": err, "retryable": True,
                                 "reason": "repetition_loop", "finish_reason": finish_reason})
            await note({"error": err})
            return response
        # A stream that closes without its final blank line: parse what is left.
        if buffer.strip():
            payload = _sse_payload(buffer)
            if payload and payload.strip() != "[DONE]":
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    data = None
                if data:
                    if data.get("usage"):
                        usage = data["usage"]
                    for choice in data.get("choices") or []:
                        if not isinstance(choice, dict):
                            continue
                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
                        delta = choice.get("delta") or choice.get("message") or {}
                        reasoning = _agent_reasoning(delta)
                        if reasoning:
                            reasoning_parts.append(reasoning)
                            await send("reasoning", {"text": reasoning})
                        content = _agent_text(delta.get("content"))
                        if content:
                            content_parts.append(content)
                            await send("content", {"text": content})
                        _merge_tool_delta(tool_calls, delta.get("tool_calls"))

        message = {
            "role": "assistant",
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": [tool_calls[index] for index in sorted(tool_calls)],
        }
        if not message["tool_calls"] and allowed_tools and finish_reason != "length":
            recovered, stripped = _extract_leaked_tool_calls(message["content"], allowed_tools)
            if recovered:
                logging.info("agent stream: recovered %d leaked tool call(s) from content",
                             len(recovered))
                message["tool_calls"] = recovered
                message["content"] = stripped
        tool_error = _agent_tool_error(message, finish_reason)
        complete = bool((finished or finish_reason) and finish_reason != "length")
        if tool_error:
            reason = "length_in_tool_call" if finish_reason == "length" else "malformed_tool_call"
            await send("error", {"error": tool_error, "retryable": True,
                                 "reason": reason, "finish_reason": finish_reason})
            await note({"error": tool_error})
        elif not message["content"].strip() and not message["tool_calls"]:
            if finish_reason == "length":
                err = ("the model hit its output token limit while reasoning before "
                       "producing a reply or tool call")
                reason = "length_in_reasoning"
            else:
                err = "the model returned neither text nor tool calls"
                reason = "empty_turn"
            await send("error", {"error": err, "retryable": True,
                                 "reason": reason, "finish_reason": finish_reason})
            await note({"error": err})
        else:
            logging.info("agent stream: %d chars, %d tool call(s), %d reasoning chars, "
                         "finish=%s complete=%s usage=%s",
                         len(message["content"]), len(message["tool_calls"]),
                         len(message["reasoning"]), finish_reason or "-", complete, usage)
            await send("done", {"message": message, "finish_reason": finish_reason,
                                "complete": complete, "usage": usage})
            await note({"message": message, "finish_reason": finish_reason,
                        "complete": complete, "usage": usage})
    except asyncio.CancelledError:
        raise
    except (ConnectionResetError, ConnectionAbortedError):
        # The page went away; the upstream is closed by the caller's context.
        pass
    except Exception as exc:  # noqa: BLE001 - a stream may fail after headers
        logging.warning("agent stream failed: %s", exc)
        try:
            await send("error", {"error": str(exc)})
        except (ConnectionResetError, ConnectionAbortedError):
            pass
        await note({"error": str(exc)})
    finally:
        try:
            await response.write_eof()
        except (ConnectionResetError, ConnectionAbortedError):
            pass
    return response


async def handle_agent(request: web.Request) -> web.StreamResponse:
    """One model turn for the page's chat sidebar.

    The page owns the conversation and the tool loop, because every tool either
    touches the page (markers, a fresh frame) or a route this server already has
    (`/sequence`, `/execute`). What lives here is the transport and its
    configuration: the endpoint, the model name and any key stay on the host, so
    the browser never holds them and no page setting can change them.

    `stream: true` asks for SSE. The upstream deltas are normalized here into
    `reasoning`, `content`, `done` and `error` events, so the page never has to
    know which provider produced them or how its tool-call deltas are shaped.
    """
    app = request.app
    if not app["llm_url"]:
        return web.json_response({
            "ok": False,
            "error": "the agent is not configured: set REBOT_LLM_URL (and REBOT_LLM_MODEL)",
        }, status=503)
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise web.HTTPBadRequest(text="'messages' must be a non-empty list")
    if len(messages) > AGENT_MAX_MESSAGES:
        raise web.HTTPBadRequest(
            text="a chat turn is limited to %d messages; drop the old frames"
                 % AGENT_MAX_MESSAGES)
    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise web.HTTPBadRequest(text="'tools' must be a list of tool schemas")
    allowed_tools = {
        str((t.get("function") or {}).get("name") or "").strip()
        for t in (tools or []) if isinstance(t, dict)
    } - {""}

    # The sidebar names its session on every turn; without the header the turn
    # still runs, untraced. The full upstream messages array is stored per turn
    # so the log is immune to the page's context compaction (§4.2).
    sid = request.headers.get("X-Rebot-Session", "")
    tools_sha = _tools_sha256(tools)
    if tools and tools_sha:
        app["tool_schemas_sha256"] = tools_sha

    async def on_turn(payload):
        if "error" in payload:
            await trace_event(app, sid, "stream_error", error=payload["error"])
            return
        await trace_event(app, sid, "model_turn",
                          messages=messages,
                          message=payload.get("message"),
                          finish_reason=payload.get("finish_reason", ""),
                          complete=payload.get("complete"),
                          usage=payload.get("usage") or {},
                          stream=bool(body.get("stream")),
                          config={"model": app["llm_model"],
                                  "temperature": app["llm_temperature"],
                                  "max_tokens": effective_max_tokens,
                                  "tools_sha256": tools_sha})

    stream = bool(body.get("stream"))
    effective_max_tokens = app["llm_max_tokens"]
    if body.get("max_tokens_bump") and effective_max_tokens > 0:
        bumped = min(max(effective_max_tokens * 2, 2048), 4096)
        ctx_limit = int((app.get("llm_context") or {}).get("tokens") or 0)
        if ctx_limit > 1024:
            bumped = min(bumped, max(effective_max_tokens, ctx_limit // 4))
        effective_max_tokens = bumped
    payload = {
        "model": app["llm_model"],
        "messages": messages,
        "stream": stream,
        "temperature": app["llm_temperature"],
    }
    if stream and not app.get("llm_stream_options_unsupported"):
        payload["stream_options"] = {"include_usage": True}
    if effective_max_tokens > 0:
        payload["max_tokens"] = effective_max_tokens
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    thinking_pref = app.get("llm_thinking")
    if body.get("disable_thinking"):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking_pref is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking_pref)}
    headers = {
        "Content-Type": "application/json",
        **vlm_boundary.SAFE_UPSTREAM_HEADERS,
    }
    if stream:
        headers["Accept"] = "text/event-stream"
    if app["llm_token"]:
        headers["Authorization"] = "Bearer " + app["llm_token"]

    # Pre-flight black-frame & image magic check on embedded image attachments.
    frame_findings = vlm_boundary.inspect_messages_for_black_frames(messages)
    if frame_findings:
        logging.warning("agent: %d suspicious/black image frame(s) attached: %s",
                        len(frame_findings), frame_findings[:3])
        await trace_event(app, sid, "black_frame_warning", findings=frame_findings[:5])

    # Bounded backoff on retryable upstream statuses (429/502/503/504),
    # honoring Retry-After clamped to 120 s, with redirects disabled.
    backoffs = (0.6, 1.2)
    text = ""
    try:
        for attempt in range(len(backoffs) + 1):
            async with app["client"].post(app["llm_url"], json=payload, headers=headers,
                                          allow_redirects=False,
                                          timeout=ClientTimeout(total=app["llm_timeout"])) as answer:
                if answer.status in vlm_boundary.RETRYABLE_HTTP_STATUSES and attempt < len(backoffs):
                    delay = vlm_boundary.compute_retry_delay(
                        attempt,
                        retry_after_header=answer.headers.get("Retry-After"),
                        base_delays=backoffs,
                    )
                    logging.info("agent %s returned %d; retrying in %.1f s",
                                 app["llm_url"], answer.status, delay)
                    await asyncio.sleep(delay)
                    continue
                if answer.status != 200:
                    try:
                        text = await vlm_boundary.read_bounded_aiohttp_text(
                            answer, max_bytes=vlm_boundary.DEFAULT_STRUCTURED_RESPONSE_CAP)
                    except vlm_boundary.VlmBoundaryError:
                        text = ""
                    if (answer.status in (400, 422) and "stream_options" in payload
                            and "stream_options" in text.lower()):
                        app["llm_stream_options_unsupported"] = True
                        payload.pop("stream_options", None)
                        logging.info("agent %s rejected stream_options; retrying without it",
                                     app["llm_url"])
                        continue
                    logging.warning("agent %s answered %d: %s", app["llm_url"],
                                    answer.status, text[:200])
                    error = "the model refused (%d): %s" % (answer.status, text[:300])
                    await trace_event(app, sid, "stream_error", error=error,
                                      status=answer.status)
                    err_body = {"ok": False, "error": error}
                    if _is_context_overflow_error(answer.status, text):
                        err_body["retryable"] = True
                        err_body["reason"] = "context_overflow"
                    return web.json_response(err_body, status=502)
                content_type = answer.headers.get("Content-Type") or ""
                if stream and "text/event-stream" in content_type:
                    return await _relay_sse(request, answer, on_turn=on_turn,
                                            allowed_tools=allowed_tools)
                # A server that ignores `stream`, or the ordinary non-streamed
                # request: read bounded bytes and validate strictly.
                text = await vlm_boundary.read_bounded_aiohttp_text(
                    answer, max_bytes=vlm_boundary.DEFAULT_CHAT_RESPONSE_CAP)
                break
    except Exception as exc:  # noqa: BLE001 - surfaced to the chat
        logging.warning("agent %s failed: %s", app["llm_url"], exc)
        await trace_event(app, sid, "stream_error", error=str(exc))
        return web.json_response({
            "ok": False,
            "error": "cannot reach the model at %s (%s)" % (app["llm_url"], exc),
        }, status=502)

    try:
        data = vlm_boundary.strict_json_loads(
            text, max_bytes=vlm_boundary.DEFAULT_CHAT_RESPONSE_CAP)
    except (json.JSONDecodeError, vlm_boundary.VlmBoundaryError) as exc:
        await trace_event(app, sid, "stream_error",
                          error="the model answered invalid or non-compliant JSON")
        return web.json_response({
            "ok": False,
            "error": "the model answered invalid JSON (%s)" % type(exc).__name__,
        }, status=502)

    message, usage = _agent_message(data)
    finish_reason = (((data.get("choices") or [{}])[0] or {}).get("finish_reason") or "")
    if not message["tool_calls"] and allowed_tools and finish_reason != "length":
        recovered, stripped = _extract_leaked_tool_calls(message["content"], allowed_tools)
        if recovered:
            logging.info("agent: recovered %d leaked tool call(s) from content", len(recovered))
            message["tool_calls"] = recovered
            message["content"] = stripped
    tool_error = _agent_tool_error(message, finish_reason)
    if tool_error:
        reason = "length_in_tool_call" if finish_reason == "length" else "malformed_tool_call"
        await trace_event(app, sid, "stream_error", error=tool_error)
        return web.json_response({"ok": False, "error": tool_error, "retryable": True,
                                  "reason": reason, "finish_reason": finish_reason}, status=502)
    if not message["content"].strip() and not message["tool_calls"]:
        if finish_reason == "length":
            err = ("the model hit its output token limit while reasoning before "
                   "producing a reply or tool call")
            reason = "length_in_reasoning"
        else:
            err = "the model returned neither text nor tool calls"
            reason = "empty_turn"
        await trace_event(app, sid, "stream_error", error=err)
        return web.json_response({
            "ok": False,
            "error": err,
            "retryable": True,
            "reason": reason,
            "finish_reason": finish_reason,
        }, status=502)
    complete = finish_reason != "length"
    logging.info("agent: %d chars, %d tool call(s), %d reasoning chars, finish=%s "
                 "complete=%s usage=%s",
                 len(message["content"]), len(message["tool_calls"]),
                 len(message["reasoning"]), finish_reason or "-", complete, usage)
    await on_turn({"message": message, "finish_reason": finish_reason,
                   "complete": complete, "usage": usage})
    return web.json_response({
        "ok": True,
        "model": data.get("model") or app["llm_model"],
        "message": message,
        "finish_reason": finish_reason,
        "complete": complete,
        "usage": usage,
    })
