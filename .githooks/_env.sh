# Sourced by every hook in .githooks/ (and by the Claude Code hooks).
#
# GUI git clients (VS Code, GitHub Desktop, IntelliJ, Tower) and Claude Code
# hook runners start hooks with a minimal PATH: no Homebrew, no ~/.local/bin
# (uv), no nvm (node -> codegraph). Extend PATH here, not in ~/.zshrc, so the
# hooks behave the same from any client on any teammate's machine.

add_to_path() {
  [ -n "$1" ] || return 0
  [ -d "$1" ] || return 0
  case ":$PATH:" in
    *":$1:"*) ;;
    *) PATH="$1:$PATH" ;;
  esac
}

# uv: standalone installer (~/.local/bin, older ~/.cargo/bin), Homebrew
# (Apple Silicon and Intel). npm globals for codegraph: Homebrew node, volta.
add_to_path "$HOME/.local/bin"
add_to_path "$HOME/.cargo/bin"
add_to_path /opt/homebrew/bin
add_to_path /usr/local/bin
add_to_path "$HOME/.volta/bin"

# nvm keeps node (and npm-global codegraph) in versioned dirs; pick the
# newest one only when codegraph is not found yet - sourcing nvm.sh is slow.
if ! command -v codegraph >/dev/null 2>&1 && [ -d "$HOME/.nvm/versions/node" ]; then
  for d in "$HOME"/.nvm/versions/node/*/bin; do
    [ -x "$d/codegraph" ] && NVM_CG_BIN="$d"
  done
  add_to_path "$NVM_CG_BIN"
fi
export PATH
