"""Download a troubleshooting-focused set of official Kubernetes docs into data/k8s/.

Source: https://github.com/kubernetes/website (content licensed CC BY 4.0).
The files are not committed to this repo; run this script to get them.

    python scripts/fetch_k8s_docs.py
"""

from pathlib import Path
from urllib.request import urlopen

BASE = "https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/"
PAGES = [
    "tasks/debug/debug-application/debug-pods.md",
    "tasks/debug/debug-application/debug-running-pod.md",
    "tasks/debug/debug-application/debug-service.md",
    "tasks/debug/debug-application/debug-init-containers.md",
    "tasks/debug/debug-application/determine-reason-pod-failure.md",
    "concepts/workloads/pods/pod-lifecycle.md",
    "concepts/workloads/pods/probes.md",
    "concepts/workloads/pods/init-containers.md",
    "concepts/workloads/pods/pod-qos.md",
    "concepts/workloads/controllers/deployment.md",
    "concepts/services-networking/service.md",
    "concepts/services-networking/ingress.md",
    "concepts/configuration/configmap.md",
    "concepts/configuration/secret.md",
    "concepts/configuration/manage-resources-containers.md",
]


def main() -> None:
    out = Path("data/k8s")
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for page in PAGES:
        with urlopen(BASE + page, timeout=30) as response:
            data = response.read()
        (out / page.rsplit("/", 1)[-1]).write_bytes(data)
        total += len(data)
        print(f"{len(data) / 1024:6.0f} KB  {page}")
    print(f"Saved {len(PAGES)} files ({total / 1024:.0f} KB) to {out}/")


if __name__ == "__main__":
    main()
