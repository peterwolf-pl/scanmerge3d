# Native iPhone to Mac transfer (prototype)

The receiver is separate from the loopback Studio server. It is authenticated with a high-entropy pairing token and requires HTTPS with a certificate trusted by iOS for the exact hostname or IP address. Do not disable ATS, install a trust-all delegate, or transmit the token on plaintext HTTP.

Start the receiver on the Mac (after installing the studio extra):

```bash
python -m scanmerge3d.transfer ~/ScanMergeWorkspace --host 0.0.0.0 --cert /path/to/server-cert.pem --key /path/to/server-key.pem
```

Use a certificate with a SAN matching the address entered in the phone. For a private local CA, provision only your own CA certificate on the phone and explicitly enable trust as appropriate; never share the server private key. Use a trusted private network and firewall the port (8766). The receiver generates a random pairing token per start unless SCANMERGE_TRANSFER_TOKEN is supplied securely in its environment. Do not commit credentials, private keys or actual scan data.

On the phone, finish a capture, open Transfer to Mac, enter the HTTPS address and token, select the session and press Send / resume. The receiver checks the declared length and SHA-256 of every file. An interrupted transfer resumes at file granularity; files already verified are skipped. A complete matching session is published atomically under captures/UUID.scanmerge, ready for Studio Refresh. A lost final response is handled by repeating the offer. Source files are retained. The transfer does not require the entire scan in memory.

Prototype limits: 32 MiB/file, 100,000 files, 100 GiB/session, one token for the receiver, foreground transfers only, manual address and token, no Bonjour, no background queue, no within-file resume, no automatic retry, no automatic deletion. Staging survives receiver restarts; remove abandoned .incoming directories only while the receiver is stopped. Use dedicated local storage and monitor disk usage. The receiver assumes a trusted local workspace; it verifies package structure and byte integrity, not image calibration or authenticity of the underlying measurements. The file-level protocol and TLS deployment still require actual device tests.
