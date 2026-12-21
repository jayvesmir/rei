#!/bin/bash
set -u

port="${BAZEL_CACHE_PORT:-9091}"
log="$RUNNER_TEMP/bazel-remote.log"

case "${1:-}" in
start)
    secrets=(BAZEL_REMOTE_S3_ACCESS_KEY_ID BAZEL_REMOTE_S3_SECRET_ACCESS_KEY BAZEL_REMOTE_S3_BUCKET
        BAZEL_REMOTE_S3_ENDPOINT BAZEL_REMOTE_S3_PREFIX)
    for name in "${secrets[@]}"; do
        if [ -z "${!name:-}" ]; then
            echo "The Bazel cache's secrets are not set, so this job builds without the cache."
            exit 0
        fi
    done
    export -n "${secrets[@]}"
    # bazel-remote takes the endpoint as host[:port] and puts https:// before it itself.
    BAZEL_REMOTE_S3_ENDPOINT="${BAZEL_REMOTE_S3_ENDPOINT#https://}"
    BAZEL_REMOTE_S3_ENDPOINT="${BAZEL_REMOTE_S3_ENDPOINT%/}"

    if [ -z "${ImageVersion:-}" ]; then
        echo "::warning::The runner has no ImageVersion for the Bazel cache's key, so this job builds without the cache."
        exit 0
    fi
    if ! compiler="$("${CC:-}" --version 2>/dev/null)"; then
        echo "::warning::\$CC --version failed for the Bazel cache's key, so this job builds without the cache."
        exit 0
    fi
    # Bazel doesn't hash the host compiler, so the key carries its version and the runner image's.
    key="$KEY_PREFIX-$(printf '%s\n%s\n%s\n' "${ImageOS:-}" "$ImageVersion" "$compiler" | shasum -a 256 | cut -c 1-16)"

    case "$(uname -s)-$(uname -m)" in
    Linux-x86_64)
        platform=linux-amd64
        sha256=6a6b64666c2238ec6b49b7b29f5e41e4149de09417a0028897c9bffe40376876
        ;;
    Linux-aarch64)
        platform=linux-arm64
        sha256=295e54fd58841211b00fb204cafc13affc6a13d8946a4520c0ecdce22626ef93
        ;;
    Darwin-arm64)
        platform=darwin-arm64
        sha256=ebde44a9dd6fd645b1ee36b6bf5fe141c3e5aa193ae59f031b50cc390cd1a0a2
        ;;
    *)
        echo "::warning::bazel-remote has no build for $(uname -sm), so this job builds without the Bazel cache."
        exit 0
        ;;
    esac

    binary="$RUNNER_TEMP/bazel-remote-2.6.4-$platform"
    if ! curl -fsSL --retry 5 -m 120 -o "$binary" "https://github.com/buchgr/bazel-remote/releases/download/v2.6.4/bazel-remote-2.6.4-$platform"; then
        echo "::warning::bazel-remote's download failed, so this job builds without the Bazel cache."
        exit 0
    fi
    if [ "$(shasum -a 256 "$binary" | cut -d ' ' -f 1)" != "$sha256" ]; then
        echo "::warning::bazel-remote's download has the wrong sha256, so this job builds without the Bazel cache."
        exit 0
    fi
    chmod +x "$binary"

    (
        export "${secrets[@]}"
        exec nohup "$binary" --dir "$RUNNER_TEMP/bazel-remote" --max_size 8 \
            --http_address "127.0.0.1:$port" --grpc_address none \
            --enable_ac_key_instance_mangling --access_log_level all \
            --s3.auth_method access_key --s3.region auto >"$log" 2>&1 </dev/null
    ) &
    proxy=$!

    deadline=$((SECONDS + 30))
    until curl -fs -m 1 -o /dev/null "http://127.0.0.1:$port/status"; do
        if ! kill -0 "$proxy" 2>/dev/null; then
            reason="$(grep -oF -e 'Endpoint url cannot have fully qualified paths.' \
                -e 'does not follow ip address or domain name standards.' -e 'invalid control character in URL' \
                -e 'invalid character' -e 'invalid port' -e 'address already in use' "$log" | head -n 1)"
            echo "::warning::bazel-remote exited at start (${reason:-for a reason its log does not name}), so this job builds without the Bazel cache."
            exit 0
        fi
        if [ "$SECONDS" -ge "$deadline" ]; then
            kill "$proxy" 2>/dev/null
            echo "::warning::bazel-remote didn't answer within 30 seconds, so this job builds without the Bazel cache."
            exit 0
        fi
        sleep 0.5
    done

    # bazel-remote answers 404 for a blob only when the bucket itself has no such object, and 500 when it can't reach it.
    missing_blob=0000000000000000000000000000000000000000000000000000000000000000
    if [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/cas/$missing_blob")" != 404 ]; then
        kill -9 "$proxy" 2>/dev/null
        wait "$proxy" 2>/dev/null
        echo "::warning::The Bazel cache's bucket didn't answer a lookup, so this job builds without the cache."
        exit 0
    fi

    echo "build --remote_cache=http://127.0.0.1:$port/$key" >>"$HOME/.bazelrc"
    # A lookup waits on the network, not on a core; Bazel still holds local actions to the machine's CPUs and memory.
    echo "build --jobs=32" >>"$HOME/.bazelrc"
    echo "started=true" >>"$GITHUB_OUTPUT"
    echo "The Bazel cache answers under the key $key."
    ;;
wait)
    empty_blob=e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
    while :; do
        written="$(grep ' PUT 200 ' "$log" | grep -cv "/cas/$empty_blob\$")"
        finished="$(grep -c 'S3 UPLOAD ' "$log")"
        if [ "$finished" -ge "$written" ] || [ "$SECONDS" -ge 600 ] ||
            ! curl -fs -m 1 -o /dev/null "http://127.0.0.1:$port/status"; then
            break
        fi
        sleep 2
    done

    stored="$(grep -c 'S3 UPLOAD .* OK$' "$log")"
    echo "$stored of $written uploads stored"
    if [ "$stored" -ne "$written" ]; then
        echo "::warning::Only $stored of the Bazel cache's $written uploads were stored."
    fi
    ;;
*)
    echo "usage: bazel_cache.sh start|wait" >&2
    exit 2
    ;;
esac
