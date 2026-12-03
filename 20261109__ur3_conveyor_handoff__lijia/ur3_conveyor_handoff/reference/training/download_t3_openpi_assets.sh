#!/usr/bin/env bash
# T3 M3: 匿名下载 openpi 训练要的公开文件, 直接放进 openpi 的下载缓存 ($OPENPI_DATA_HOME/<桶>/<路径>),
# openpi 的 maybe_download 看到本地已有就不再访问网络。
#   为什么不让 openpi 自己下: 共用账号 ~/.config/gcloud 里有别人的 application_default_credentials.json,
#   gcsfs 会拿它去访问公开桶, 结果 403 Forbidden (troubleshooting #41)。别人的凭据不碰, 用 curl 走匿名 HTTPS。
# 内容: gs://openpi-assets/<PREFIXES> (默认 checkpoints/pi05_base/params/, 约 12.4 GB), gs://big_vision/paligemma_tokenizer.model
#   E2 (LIBERO) 要 openpi 训好的 pi05_libero: PREFIXES=checkpoints/pi05_libero/ bash download_t3_openpi_assets.sh (约 12 GB, 含 assets/ 里的归一化统计)
# 每个文件按 GCS JSON API 给的 size 和 md5Hash 核对, 已存在且核对通过的跳过。
set -uo pipefail
PS1="${PS1:-}"
source "$HOME/workspace/chenguangyu/env.sh"

PY="$PROJ/envs/$ENV_ISAACLAB/bin/python"
fetch_prefix() {  # fetch_prefix <bucket> <prefix>
    "$PY" -I - "$1" "$2" "$OPENPI_DATA_HOME" <<'PY'
import base64, hashlib, json, os, subprocess, sys, time, urllib.parse, urllib.request
bucket, prefix, home = sys.argv[1:]
items, token = [], None
while True:
    q = {"prefix": prefix, "fields": "items(name,size,md5Hash),nextPageToken", "maxResults": "1000"}
    if token:
        q["pageToken"] = token
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?" + urllib.parse.urlencode(q)
    d = json.load(urllib.request.urlopen(url, timeout=60))
    items += d.get("items", [])
    token = d.get("nextPageToken")
    if not token:
        break
total = sum(int(i["size"]) for i in items)
print(f"{bucket}/{prefix}: {len(items)} 个对象, {total / 1e9:.2f} GB", flush=True)

def md5_b64(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return base64.b64encode(h.digest()).decode()

bad = 0
for it in items:
    name, size, md5 = it["name"], int(it["size"]), it.get("md5Hash")
    if name.endswith("/"):
        continue
    dst = os.path.join(home, bucket, name)
    if os.path.exists(dst) and os.path.getsize(dst) == size and (md5 is None or md5_b64(dst) == md5):
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    src = f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(name)}"
    for attempt in range(4):
        r = subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", dst + ".part", src])
        if r.returncode == 0 and os.path.getsize(dst + ".part") == size and (md5 is None or md5_b64(dst + ".part") == md5):
            os.replace(dst + ".part", dst)
            break
        time.sleep(10 * (attempt + 1))
    else:
        print("  !! 失败:", name, flush=True)
        bad += 1
print(f"  完成, 失败 {bad} 个", flush=True)
sys.exit(1 if bad else 0)
PY
}

rc=0
PREFIXES="${PREFIXES:-checkpoints/pi05_base/params/}"
for p in $PREFIXES; do fetch_prefix openpi-assets "$p" || rc=1; done
# big_vision 桶允许匿名读文件, 但不允许匿名列目录 (401), 所以单个文件直接下, 用 HEAD 里的 md5 核对
TOK="$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
want=$(curl -sI https://storage.googleapis.com/big_vision/paligemma_tokenizer.model | tr -d '\r' | sed -n 's/^x-goog-hash: md5=//p')
have=$([ -f "$TOK" ] && md5sum "$TOK" | cut -c1-32 | xxd -r -p | base64)
if [ "$want" != "$have" ]; then
    mkdir -p "$(dirname "$TOK")"
    curl -sSfL --retry 3 -o "$TOK.part" https://storage.googleapis.com/big_vision/paligemma_tokenizer.model && mv "$TOK.part" "$TOK" || rc=1
fi
echo "tokenizer md5: 期望 $want / 本地 $(md5sum "$TOK" | cut -c1-32 | xxd -r -p | base64)"
for p in $PREFIXES; do du -sh "$OPENPI_DATA_HOME/openpi-assets/$p" 2>/dev/null; done
du -sh "$OPENPI_DATA_HOME"/big_vision 2>/dev/null
[ "$rc" = 0 ] && echo "__DONE__" || echo "__FAILED__"
exit "$rc"
