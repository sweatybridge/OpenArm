/* Host URL, token and the optional trusted CA, persisted like the page's
 * localStorage. The CA replaces the iOS profile install the browser needs:
 * the app evaluates the server certificate against it directly.
 */
import Foundation
import Security
import Combine

final class SettingsStore: ObservableObject {
    @Published var hostURL: String {
        didSet { UserDefaults.standard.set(hostURL, forKey: "rebot.host") }
    }
    @Published var token: String {
        didSet { UserDefaults.standard.set(token, forKey: "rebot.token") }
    }
    @Published var caDER: Data? {
        didSet { UserDefaults.standard.set(caDER, forKey: "rebot.ca") }
    }

    init() {
        hostURL = UserDefaults.standard.string(forKey: "rebot.host") ?? ""
        token = UserDefaults.standard.string(forKey: "rebot.token") ?? ""
        caDER = UserDefaults.standard.data(forKey: "rebot.ca")
    }

    static func loadCameraSlot() -> String {
        UserDefaults.standard.string(forKey: "rebot.phone.cam") == "cam2" ? "cam2" : "cam1"
    }

    static func saveCameraSlot(_ slot: String) {
        UserDefaults.standard.set(slot == "cam2" ? "cam2" : "cam1", forKey: "rebot.phone.cam")
    }

    var baseURL: URL? {
        var text = hostURL.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { return nil }
        if !text.contains("://") { text = "https://" + text }
        if text.hasSuffix("/") { text.removeLast() }
        guard let url = URL(string: text), url.host != nil else { return nil }
        return url
    }

    var caCertificate: SecCertificate? {
        guard let caDER else { return nil }
        return SecCertificateCreateWithData(nil, caDER as CFData)
    }

    /// Accepts DER (.cer/.der) or PEM (.pem/.crt) certificate data (including CRLF
    /// line endings and multi-cert chains, preferring the root/CA certificate).
    func importCA(data: Data) -> Bool {
        if let text = String(data: data, encoding: .utf8), text.contains("-----BEGIN CERTIFICATE-----") {
            var certs: [Data] = []
            for chunk in text.components(separatedBy: "-----BEGIN CERTIFICATE-----").dropFirst() {
                guard let body = chunk.components(separatedBy: "-----END CERTIFICATE-----").first else { continue }
                if let der = Data(base64Encoded: body, options: .ignoreUnknownCharacters),
                   SecCertificateCreateWithData(nil, der as CFData) != nil {
                    certs.append(der)
                }
            }
            // make_cert.py writes leaf + CA into cert.pem, while ca.pem has just the CA.
            guard let chosen = certs.last else { return false }
            caDER = chosen
            return true
        }
        guard SecCertificateCreateWithData(nil, data as CFData) != nil else { return false }
        caDER = data
        return true
    }
}
