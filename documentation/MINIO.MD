# MiniO

**Prerequisites**
- `kubectl` CLI tool
- `helm` CLI tool
- A running Kubernetes cluster

### Step 1: Install the MinIO Operator
```
helm repo add minio https://operator.min.io/
helm install --namespace minio-operator --create-namespace operator minio/operator
```
### Step 2: Create `config.env` File
Create a file named `config.env` locally
Place the following two lines inside it. These will be the master credentials for MinIO.
```
export MINIO_ROOT_USER="MINIO_USER"
export MINIO_ROOT_PASSWORD="MINIO_ADMIN"
```

### Step 3: Create the Kubernetes Secret
Create a new namespace for MinIO, then create the credentials secret from the file
```
kubectl create namespace minio-tenant
kubectl create secret generic my-minio-creds --from-file=config.env -n minio-tenant
```

### Step 4: Create the MinIO Tenant Manifest
Create a file named `minio-tenant.yaml` with the following content. This defines the MinIO cluster and tells it which secret to use for credentials.
```
apiVersion: minio.min.io/v2
kind: Tenant
metadata:
  name: my-minio
  namespace: minio-tenant
spec:
  pools:
  - name: pool-0
    servers: 4
    volumesPerServer: 1
    volumeClaimTemplate:
      metadata:
        name: data0 
      spec:
        accessModes:
          - ReadWriteOnce
        resources:
          requests:
            storage: 20Gi
        storageClassName: gp2

  configuration:
    name: my-minio-creds

  features:
    bucketDNS: false
    enableSFTP: false
    domains:
      console: ""
      minio: []

  prometheusOperator: false
```

### Step 5: Deploy MinIO
Apply the manifest to your cluster.
```
kubectl apply -f minio-tenant.yaml -n minio-tenant
```

### Step 6: Verify and Connect
Watch the Pods Start
- It will take a few minutes for the EBS volumes to be provisioned and the container images to download.
```
kubectl get service -n minio-tenant
```

Open a new terminal and start port-forwarding, replacing `XXXX` with the port found above (e.g., `9443`).
```
kubectl port-forward -n minio-tenant service/my-minio-console 9001:XXXX
```

Open a browser to `http://127.0.0.1:9001` and log in
```
kubectl port-forward -n minio-tenant service/my-minio-console 9001:XXXX
```