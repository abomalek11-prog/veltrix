"""The Kubernetes manifests agree with the image, the API and the platform.

No cluster is needed: `kubectl kustomize` only renders the YAML.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from veltrix.serving.app import create_app

ROOT = Path(__file__).resolve().parents[2]
K8S = ROOT / "deploy" / "k8s"
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
TERRAFORM = "\n".join(
    f.read_text(encoding="utf-8") for f in sorted((ROOT / "deploy" / "terraform").glob("*.tf"))
)
MIB = {"Mi": 1, "Gi": 1024}

pytestmark = pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl not installed")


def mib(quantity: str) -> int:
    number, unit = re.fullmatch(r"(\d+)(Mi|Gi)", quantity).groups()
    return int(number) * MIB[unit]


def render(path: str) -> dict[str, dict]:
    out = subprocess.run(
        ["kubectl", "kustomize", str(K8S / path)], capture_output=True, text=True, check=True
    ).stdout
    return {d["kind"]: d for d in yaml.safe_load_all(out)}


@pytest.fixture(scope="module", params=["base", "overlays/local"])
def objects(request):
    return render(request.param)


@pytest.fixture(scope="module")
def pod(objects):
    return objects["Deployment"]["spec"]["template"]["spec"]


@pytest.fixture(scope="module")
def api(pod):
    return pod["containers"][0]


def test_port_and_user_are_those_of_the_image(pod, api):
    assert api["ports"][0]["containerPort"] == int(re.search(r"EXPOSE (\d+)", DOCKERFILE)[1])
    assert pod["securityContext"]["runAsUser"] == int(re.search(r"--uid (\d+)", DOCKERFILE)[1])


def test_probes_call_routes_the_api_has(api):
    routes = {r.path for r in create_app().routes}
    probes = {
        p: api[p]["httpGet"]["path"] for p in ("startupProbe", "readinessProbe", "livenessProbe")
    }
    assert set(probes.values()) <= routes
    # A liveness probe on /ready would restart a pod that is only still loading.
    assert probes["livenessProbe"] == "/health" and probes["readinessProbe"] == "/ready"
    # A failed startup probe restarts too. A model that cannot load must leave the
    # pod running and not ready, where /ready and /v1/models give the reason.
    assert probes["startupProbe"] == "/health"


def test_every_container_meets_the_restricted_pod_security_standard(pod):
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    for c in pod["initContainers"] + pod["containers"]:
        sc = c["securityContext"]
        assert sc["allowPrivilegeEscalation"] is False and sc["capabilities"]["drop"] == ["ALL"]
        assert sc["readOnlyRootFilesystem"] is True
        assert "memory" in c["resources"]["limits"] and "memory" in c["resources"]["requests"]


def test_the_api_writes_only_to_mounted_volumes(pod, api):
    mounts = {m["mountPath"]: m for m in api["volumeMounts"]}
    env = {e["name"]: e["value"] for e in api["env"]}
    assert mounts[env["VELTRIX_MODEL_BUNDLE"]]["readOnly"] is True
    assert str(Path(env["VELTRIX_PREDICTION_LOG"]).parent.as_posix()) in mounts
    assert "/tmp" in mounts


def test_a_rollout_fits_into_the_namespace_quota(objects, pod, api):
    spec = objects["Deployment"]["spec"]
    most_pods = spec["replicas"] + spec["strategy"]["rollingUpdate"]["maxSurge"]
    limit = mib(api["resources"]["limits"]["memory"])
    init = max(mib(c["resources"]["limits"]["memory"]) for c in pod["initContainers"])
    quota = mib(re.search(r'"limits\.memory"\s*=\s*"(\w+)"', TERRAFORM)[1])
    assert most_pods * max(limit, init) <= quota
    assert most_pods <= int(re.search(r'pods\s*=\s*"(\d+)"', TERRAFORM)[1])
    request = mib(api["resources"]["requests"]["memory"])
    assert most_pods * request <= mib(re.search(r'"requests\.memory"\s*=\s*"(\w+)"', TERRAFORM)[1])


def test_one_pod_always_serves(objects):
    spec = objects["Deployment"]["spec"]
    rolling = spec["strategy"]["rollingUpdate"]
    assert spec["replicas"] - rolling["maxUnavailable"] >= 1
    assert objects["PodDisruptionBudget"]["spec"]["minAvailable"] < spec["replicas"]


def test_service_and_policies_select_the_pods(objects):
    labels = objects["Deployment"]["spec"]["template"]["metadata"]["labels"]
    assert objects["Service"]["spec"]["selector"].items() <= labels.items()
    assert (
        objects["PodDisruptionBudget"]["spec"]["selector"]["matchLabels"].items() <= labels.items()
    )
    policy = objects["NetworkPolicy"]["spec"]
    assert policy["podSelector"]["matchLabels"].items() <= labels.items()
    assert policy["policyTypes"] == ["Ingress", "Egress"] and "egress" not in policy


def test_namespace_is_the_one_terraform_creates(objects):
    name = re.search(r'variable "namespace".*?default\s*=\s*"([\w-]+)"', TERRAFORM, re.S)[1]
    assert {o["metadata"]["namespace"] for o in objects.values()} == {name}


def test_local_overlay_pins_images_and_matches_the_port_mapping():
    local = render("overlays/local")
    spec = local["Deployment"]["spec"]["template"]["spec"]
    images = [c["image"] for c in spec["initContainers"] + spec["containers"]]
    assert all(":" in i and not i.endswith(":latest") for i in images)
    node_port = local["Service"]["spec"]["ports"][0]["nodePort"]
    assert f"container_port = {node_port}" in TERRAFORM
