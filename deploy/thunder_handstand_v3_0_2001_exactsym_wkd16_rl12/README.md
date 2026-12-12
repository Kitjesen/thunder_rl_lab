# `thunder_handstand_v3_0_2001_exactsym_wkd16_rl12` — Deployment Config & Golden Package

This directory tracks the exact, version-controlled BrainStem `PolicyPackage v2` configuration (`policy.yaml`), 6-step parity test vectors (`golden.json`), and full SHA-256 manifest (`SHA256SUMS.txt`) for the verified **`v3.0_2001 + ExactSym`** champion policy.

Binary artifacts (`model.onnx`, pre-packed tarball, TorchScript `.pt`, 31 s HD demo video, and diagnostic plots) are hosted on GitHub Release [`v0.3.2`](https://github.com/Kitjesen/thunder_rl_lab/releases/tag/v0.3.2) (per `.gitignore` binary policy).

## Quick Assembly & Robot Deployment (Thunder V5 / RDK S100P)

### Option A — Download turnkey tarball (recommended)
```bash
gh release download v0.3.2 --repo Kitjesen/thunder_rl_lab \
  -p "thunder_handstand_v3_0_2001_exactsym_wkd16_rl12-policy-pkg.tar.gz" \
  -p "SHA256SUMS.txt"
sha256sum -c --ignore-missing SHA256SUMS.txt

tar -xzf thunder_handstand_v3_0_2001_exactsym_wkd16_rl12-policy-pkg.tar.gz -C /tmp
/opt/doso/current/bin/doso-cli validate /tmp/thunder_handstand_v3_0_2001_exactsym_wkd16_rl12
/opt/doso/current/bin/doso-cli push /tmp/thunder_handstand_v3_0_2001_exactsym_wkd16_rl12 --slot flat --activate
```

### Option B — Pair this directory's configs with standalone ONNX
```bash
gh release download v0.3.2 --repo Kitjesen/thunder_rl_lab \
  -p "thunder_handstand_v3_0_2001_exactsym_wkd16_rl12.onnx" \
  -O model.onnx
sha256sum -c --ignore-missing SHA256SUMS.txt
```

Full evaluation metrics, abrupt step start/stop & oscillation analysis, 31 s power budget, and demo video links: [`docs/handstand_spin.md`](../../docs/handstand_spin.md).
