#!/bin/bash
# SHA-256 of the concatenated 14 token-array digests from bench_long.
matrix_digest() {
    case "$1" in
        35) echo df97a8daa9935dc1235d81ec298f5d32223c03e548f17181c08a895c95b5d68e ;;
        38) echo a8715b5ae98c68e18eaf6f303874f36f9bea3113d30de15868146df5d9792d93 ;;
        *) echo "unknown matrix variant" >&2; return 2 ;;
    esac
}
