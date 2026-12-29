# The platform under the API (docs/15): a cluster, and a namespace with limits.
# What runs inside the namespace is in deploy/k8s and is applied with kubectl.
#
#   terraform -chdir=deploy/terraform init
#   terraform -chdir=deploy/terraform apply
#   terraform -chdir=deploy/terraform destroy

provider "kind" {}

resource "kind_cluster" "this" {
  name           = var.cluster_name
  node_image     = var.node_image == "" ? null : var.node_image
  wait_for_ready = true

  kind_config {
    kind        = "Cluster"
    api_version = "kind.x-k8s.io/v1alpha4"

    node {
      role = "control-plane"
      # NodePort 30080 of the node -> 127.0.0.1 of the host. Localhost only:
      # the API has no authentication.
      extra_port_mappings {
        container_port = 30080
        host_port      = var.host_port
        listen_address = "127.0.0.1"
      }
    }
  }
}

provider "kubernetes" {
  host                   = kind_cluster.this.endpoint
  cluster_ca_certificate = kind_cluster.this.cluster_ca_certificate
  client_certificate     = kind_cluster.this.client_certificate
  client_key             = kind_cluster.this.client_key
}

resource "kubernetes_namespace_v1" "app" {
  metadata {
    name = var.namespace
    labels = {
      "app.kubernetes.io/part-of" = "veltrix"
      # The API server refuses pods that run as root, add capabilities or lack
      # a seccomp profile. A manifest cannot quietly drop its own hardening.
      "pod-security.kubernetes.io/enforce" = "restricted"
    }
  }
}

# The most the namespace may reserve. Sized for two API pods on a laptop with
# 8 GB; deploy/k8s is tested against these numbers.
resource "kubernetes_resource_quota_v1" "app" {
  metadata {
    name      = "compute"
    namespace = kubernetes_namespace_v1.app.metadata[0].name
  }
  spec {
    hard = {
      pods              = "4"
      "requests.cpu"    = "2"
      "requests.memory" = "3Gi"
      "limits.memory"   = "5Gi"
    }
  }
}

# With a quota on memory, a container without a request or limit is refused.
# These defaults apply to one that sets none.
resource "kubernetes_limit_range_v1" "app" {
  metadata {
    name      = "defaults"
    namespace = kubernetes_namespace_v1.app.metadata[0].name
  }
  spec {
    limit {
      type = "Container"
      default = {
        memory = "256Mi"
      }
      default_request = {
        cpu    = "50m"
        memory = "64Mi"
      }
    }
  }
}
