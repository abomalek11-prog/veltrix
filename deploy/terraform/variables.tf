variable "cluster_name" {
  description = "Name of the local kind cluster."
  type        = string
  default     = "veltrix"
}

variable "namespace" {
  description = "Namespace the API is deployed into (deploy/k8s)."
  type        = string
  default     = "veltrix"
}

variable "host_port" {
  description = "Port on 127.0.0.1 that reaches the API."
  type        = number
  default     = 8080
}

variable "node_image" {
  description = "Node image, which fixes the Kubernetes version. Empty: the default of the installed kind."
  type        = string
  default     = ""
}
