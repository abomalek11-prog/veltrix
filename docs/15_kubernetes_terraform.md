# 15 — Kubernetes and Terraform

**Status:** Phase 8. The API runs as two replicas on a local Kubernetes cluster. Terraform creates the cluster and the namespace with its limits. Everything was run on a one-node cluster on the development laptop and in CI; nothing runs in a cloud.

## 1. Who owns what

| Layer | Tool | Contains | Changes |
|-------|------|----------|---------|
| Platform | Terraform ([`deploy/terraform`](../deploy/terraform/main.tf)) | Cluster, namespace, security level, resource quota, default limits | Rarely, by whoever runs the cluster |
| Application | Kustomize ([`deploy/k8s`](../deploy/k8s/base/kustomization.yaml)) | Deployment, Service, disruption budget, network policy | With every release |

The split follows who is allowed to change what. An application manifest can ask for memory, but it cannot raise the quota or lower the security level of its own namespace.

Terraform keeps a **state file**: what it created last time. `plan` compares code, state and reality, and shows the difference before anything changes. Here the state is a local file and is not committed.

## 2. Run it (Windows PowerShell)

Needs Docker Desktop, `kubectl`, `kind` and `terraform`.

```powershell
terraform -chdir=deploy/terraform init
terraform -chdir=deploy/terraform apply          # cluster "veltrix" + namespace, about 3 min the first time

python -m veltrix.serving.bundle --out dist/model-bundle
docker build -t veltrix-api:local .
docker build -f deploy/models.Dockerfile -t veltrix-models:local dist/model-bundle
kind load docker-image veltrix-api:local veltrix-models:local --name veltrix

kubectl apply -k deploy/k8s/overlays/local
kubectl -n veltrix rollout status deployment/veltrix-api
# http://127.0.0.1:8080/docs

terraform -chdir=deploy/terraform destroy        # removes the cluster and everything in it
```

`terraform apply` switches the current `kubectl` context to `kind-veltrix`. A local cluster has no image registry, so `kind load` copies the images into the node.

## 3. The workload ([`deployment.yaml`](../deploy/k8s/base/deployment.yaml))

| Choice | Why |
|--------|-----|
| Two replicas, rolling update with `maxSurge: 1`, `maxUnavailable: 0` | A new pod must be ready before an old one is stopped. |
| **Models are a second image**, copied into the pod by an init container | docs/12 keeps code and models apart. On Compose the bundle is a mounted folder; a cluster has no shared folder. As an image, a model release has a tag, is immutable, and rolls out and back with the same commands as code. |
| Startup, readiness and liveness probes | Three different questions: has it finished loading (`/health`, up to 3 min), may it receive traffic (`/ready`), is the process stuck (`/health`). Models load before the server listens, so `/health` answers only when loading is over. A startup or liveness probe on `/ready` would restart, in a loop, a pod whose model cannot be loaded; such a pod has to stay up and say why. Until the Phase 10 review the startup probe did call `/ready` (docs/17). |
| Memory request 900Mi, limit 1536Mi, no CPU limit | The request is what the scheduler reserves, from the measured 800 MB. The limit is where the kernel kills the container. A CPU limit would throttle requests while cores are idle. |
| `preStop: sleep 5` | Removing a pod from the Service and stopping it happen in parallel. The pause lets requests already on their way finish. |
| Non-root user, read-only root filesystem, no capabilities, no service account token | Same hardening as in Compose. The API never calls Kubernetes, so it gets no credentials for it. |

Around it:

- **Service** ([`service.yaml`](../deploy/k8s/base/service.yaml)): one stable name in front of the pods. Only pods that pass the readiness probe receive traffic.
- **PodDisruptionBudget** ([`pdb.yaml`](../deploy/k8s/base/pdb.yaml)): draining a node may not take the last serving pod. It does not protect against a crash.
- **NetworkPolicy** ([`networkpolicy.yaml`](../deploy/k8s/base/networkpolicy.yaml)): the pods accept connections on the API port and may open none. A model server that needs no database, DNS or internet should not be able to reach them.

The [`local` overlay](../deploy/k8s/overlays/local/kustomization.yaml) changes three things for a laptop: image tags, a NodePort that Terraform maps to `127.0.0.1:8080`, and a rollout that replaces one pod at a time (`maxSurge: 0`), because a third pod does not fit into the memory.

## 4. The platform ([`main.tf`](../deploy/terraform/main.tf))

| Resource | Why |
|----------|-----|
| `kind_cluster` | One node in a Docker container. The API port is published on localhost only: there is no authentication. |
| Namespace with `pod-security.kubernetes.io/enforce: restricted` | The API server itself refuses a pod that runs as root, keeps capabilities or has no seccomp profile. The hardening no longer depends on every manifest remembering it. |
| ResourceQuota | Upper bound for the namespace: 4 pods, 3Gi memory requested, 5Gi memory limits. |
| LimitRange | Defaults for a container that sets no request or limit. With a quota on memory, such a container would otherwise be refused. |

Provider versions are pinned in `.terraform.lock.hcl` for Windows and Linux, with checksums.

## 5. Tests

| Where | What |
|-------|------|
| [`tests/deploy`](../tests/deploy/test_k8s.py), no cluster | Renders base and overlay with `kubectl kustomize` and compares them with the rest of the repository: port and user of the Dockerfile, probe paths that the API really has, the restricted security settings on every container, the most pods of a rollout against the quota in Terraform, the NodePort against Terraform's port mapping, selectors against pod labels. |
| `kubernetes` job in [`ci.yml`](../.github/workflows/ci.yml) | On every push: `terraform fmt`, `validate` and `apply` on a kind cluster, both images built with the demo models (docs/12), deployed, endpoints called. Then: a pod without hardening is refused, a pod cannot open a connection, and a rolling restart finishes. |

## 6. Verification

Checked on 2026-12-29 on the development laptop: Docker Desktop with 3.7 GiB, kind 0.33.0 (Kubernetes 1.37.0), Terraform 1.17.3, the three real production models (demand-h1 v4, demand-h24 v4, leak-detector v2), simulated data.

| Check | Result |
|-------|--------|
| `terraform apply` | 4 resources in 3 min 25 s, including the download of the node image |
| First rollout | Both pods ready after 31 s |
| One simulated day through the Service (`monitoring.replay`) | 96 forecast and 16 leak requests, all 200. Both pods had written forecasts to their log. |
| Outgoing connection from a pod (cluster API and 1.1.1.1) | Blocked. Connected after the policy was deleted, blocked again after it was applied. Requests to the API were answered throughout. |
| `kubectl run` of a plain busybox pod | Refused: `violates PodSecurity "restricted"` |
| One pod deleted | 10 of 10 requests in the next 10 s answered 200. A replacement was ready within 40 s. |
| Rolling restart, `GET /ready` every 0.3 s | 269 requests, 0 failed. 47 s. |
| **Model bundle with one damaged file rolled out** | The new pod never became ready: the bundle check (docs/12) refused the model and `/ready` answered 503. The old pod kept serving: 166 requests, 0 failed. `kubectl rollout undo` restored two ready pods. |
| Docker Desktop restarted | The cluster came back, both pods restarted once and became ready. |

Node memory with two pods: 2.3 to 2.6 GiB of 3.7.

The request counts come from one client asking `/ready`. They show that the Service never pointed at a pod that could not answer. They are not a load test.

## 7. Not yet

- **No registry and no cloud.** Images are copied into the node. With a registry the model image tag would be the bundle id, not `local`. A cloud cluster and the bucket for DVC (docs/10) would be more Terraform resources; they cost money, so they are not here.
- **Terraform state is a local file.** A team needs a remote backend with locking.
- **`rollout undo` is the emergency tool.** It leaves the cluster different from Git. The lasting fix is to apply the previous configuration again.
- **A failed rollout waits.** With the damaged bundle the Deployment stayed at one of two serving pods until someone undid it. Nothing notifies anyone.
- **No autoscaling.** A HorizontalPodAutoscaler needs a metrics server, and one node has nothing to scale onto.
- **Prometheus and Grafana are not in the cluster.** Counters live in each pod (docs/13), so Prometheus would have to scrape every pod, not the Service. The network policy would need a rule for it.
- **The prediction log is per pod and lost with the pod.** The accuracy job (docs/13) needs it; in a cluster it must be shipped to shared storage.
- **No TLS, no authentication, no Ingress.** The port is on localhost only.

## 8. Interview answer

> "I split the deployment by ownership. Terraform creates the cluster and the namespace with its quota and the restricted pod security level, so the hardening is enforced by the API server and not by each manifest. Kustomize holds the workload: two replicas, a rolling update that waits for readiness, and three probes that answer three different questions. The models are a second image that an init container copies into the pod, so a model release is versioned and rolls back like code. I tested the failure case, not only the happy path: I rolled out a bundle with a damaged file. The service refused to load it, the pod never became ready, the old pod kept answering every request, and one command rolled it back. The manifests also have tests without a cluster, for example that a rollout fits into the quota Terraform sets."
