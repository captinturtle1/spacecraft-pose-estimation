# Kubeflow Trainer

**Prerequisites**
- `kubectl` CLI tool
- `helm` CLI tool
- A running Kubernetes cluster

### Step 1: Install the Training Operator

The operator is a collection of Kubernetes resources for PyTorchJob, TFJob, etc., and a controller that manages them. To install it, apply the official manifest directly from the Kubeflow GitHub repository.

This command installs the operator and all its related resources into the `kubeflow` namespace.
```
kubectl apply -k "[github.com/kubeflow/training-operator/manifests/overlays/standalone](https://github.com/kubeflow/training-operator/manifests/overlays/standalone)"
```

This command will create the kubeflow namespace if it doesn't exist, along with all the necessary roles, service accounts, and the operator's deployment.

### Step 2: Verify the Installation

After applying the manifest, check that the operator's pod starts up and enters a Running state.
```
kubectl get pods -n kubeflow -w
```

Look for a pod named something like training-operator-xxxxxxxxxx-xxxxx. Once its status is 1/1 Running, the operator is ready to accept training jobs.
```
NAME                                  READY   STATUS    RESTARTS   AGE
training-operator-7dc56b6448-lpvpk    1/1     Running   0          5m
```

### Step 3: (Optional) Configure GPU Support

If you want to use GPUs, you need to add the configuration in the manifest:

```
resources:
    limits:
        nvidia.com/gpu: 1
```