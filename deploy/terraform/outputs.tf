output "kubectl_context" {
  description = "kubectl context of the cluster."
  value       = "kind-${kind_cluster.this.name}"
}

output "namespace" {
  value = kubernetes_namespace_v1.app.metadata[0].name
}

output "api_url" {
  description = "The API, once deploy/k8s/overlays/local is applied."
  value       = "http://127.0.0.1:${var.host_port}"
}
