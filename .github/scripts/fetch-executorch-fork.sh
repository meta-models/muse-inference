#!/usr/bin/env bash
# Fetch the pinned ExecuTorch fork on a GitHub-hosted runner with a read-only deploy key.
# The repository's GITHUB_TOKEN cannot read the fork; self-hosted runners use their own SSH setup.
set -euo pipefail
: "${EXECUTORCH_FORK_DEPLOY_KEY:?Set the EXECUTORCH_FORK_DEPLOY_KEY secret to a read-only deploy key for the ExecuTorch fork}"
url=$(git config -f .gitmodules submodule.third-party/executorch.url)
case "$url" in
  *@github.com:*) ;;
  *) echo "Unexpected ExecuTorch fork URL: $url" >&2; exit 1 ;;
esac
ssh_dir=$(mktemp -d "${RUNNER_TEMP:-/tmp}/fork-ssh.XXXXXXXX")
trap 'rm -rf -- "$ssh_dir"' EXIT
(umask 077 && printf '%s\n' "$EXECUTORCH_FORK_DEPLOY_KEY" > "$ssh_dir/key")
# GitHub's published SSH host key.
echo 'github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl' > "$ssh_dir/known_hosts"
# A deploy key signs in as git@, not as the org certificate user the submodule URL names.
git config submodule.third-party/executorch.url "git@github.com:${url#*@github.com:}"
GIT_SSH_COMMAND="ssh -i $ssh_dir/key -o IdentitiesOnly=yes -o UserKnownHostsFile=$ssh_dir/known_hosts -o StrictHostKeyChecking=yes" \
  git -c submodule.recurse=false submodule update --init --depth 1 third-party/executorch
git -C third-party/executorch rev-parse HEAD
