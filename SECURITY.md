<!-- Modified by ifndevsol for Splash Steering. See NOTICE. -->
# Security

Do not post sensitive details publicly. For a problem specific to this fork,
use GitHub's private reporting option if available. Otherwise, ask the
[maintainer](https://github.com/ifndevsol) for a private channel by opening a
[contact request](https://github.com/ifndevsol/splash-steering/issues) without
technical details. For upstream Splash, follow its [reporting policy](https://github.com/incoai/splash/security/policy).
Share the commit, macOS version and reproduction steps only in private.

Use trusted vector files and check their source hashes. A format or CRC check
cannot identify the author or model. The [live default](docs/steering.md#read-replace-and-clear-the-live-default)
affects other clients. Keep the listener on loopback and do not forward this
endpoint. `X-Splash-Control: 1` is not authentication. A local process can set
it too. Use an API key if you do not trust every local client.

Splash serves on `127.0.0.1`, and authentication is off by default. Before
exposing the server beyond the local machine, set a key with `SPLASH_API_KEY`
or `splash serve --api-key`; API requests then need it as a bearer token or
`x-api-key`. `--allowed-origin '*'` lets every web page open in a browser that
reaches the server use it, so set a key with it. Crash traces, which Splash
records only with `SPLASH_CRASH_TRACE=1`, can contain private conversation
data in plain text. PDFs and videos in a request, with the pages and frames made
from them, lie in temporary files in plain text while the request uses them. The
SSD cache is encrypted. The key of a persistent one (`--persistent-cache`) lies
in a file only your account can read, so a program that runs as you can read
that cache. Exposing the server without a key or a proxy is outside the threat
model.
