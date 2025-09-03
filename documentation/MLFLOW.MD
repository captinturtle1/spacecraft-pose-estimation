# MLflow

**Prerequisites**
- `kubectl` CLI tool
- `helm` CLI tool
- A running Kubernetes cluster
- A MinIO tenant available for artifact storage

### Step 1: Create a Namespace

```
kubectl create namespace mlflow
```

### Step 2: Create an Artifact Bucket in MinIO

Create the bucket where MLflow will store artifacts.


### Step 3: Install PostgreSQL (MLflow Backend Store)

Install a small PostgreSQL instance with Helm.

```
helm repo add bitnami https://charts.bitnami.com/bitnami
helm repo update
```

```
helm install mlflow-pg bitnami/postgresql \
  --namespace mlflow \
  --set auth.database=mlflow \
  --set auth.username=mlflow \
  --set auth.password="change-me-please" \
  --set primary.persistence.size=8Gi
```

Grab the service DNS name (looks like `mlflow-pg-postgresql.mlflow.svc.cluster.local`).

```
kubectl get svc -n mlflow
```

### Step 4: Create an ENV File for MLflow

Create a file named `mlflow.env` locally with your values. Replace anything in ALL‑CAPS.

```
MLFLOW_S3_ENDPOINT_URL=http://minio.minio-tenant.svc.cluster.local:9000
AWS_ACCESS_KEY_ID=MINIO_USER
AWS_SECRET_ACCESS_KEY=MINIO_PASS
AWS_DEFAULT_REGION=us-east-1
AWS_S3_ADDRESSING_STYLE=path

# Backend store (PostgreSQL)
MLFLOW_BACKEND_STORE_URI=postgresql+psycopg2://mlflow:change-me-please@mlflow-pg-postgresql.mlflow.svc.cluster.local:5432/mlflow
MLFLOW_ARTIFACTS_DESTINATION=s3://mlflow
```

Create a Kubernetes Secret from it:
```
kubectl create secret generic mlflow-env \
  --from-env-file=mlflow.env \
  -n mlflow
```

### Step 5: Create the MLflow Deployment & Service

Create a file named `mlflow.yaml` with the following content. This runs `mlflow server` and serves artifacts to MinIO.

```
apiVersion: apps/v1
kind: Deployment
metadata:
  name: mlflow
  namespace: mlflow
spec:
  replicas: 1
  selector:
    matchLabels:
      app: mlflow
  template:
    metadata:
      labels:
        app: mlflow
    spec:
      containers:
        - name: mlflow
          image: bitnami/mlflow:latest
          imagePullPolicy: IfNotPresent
          envFrom:
            - secretRef:
                name: mlflow-env
          # Use a shell so ${VAR} in args gets expanded
          command: ["/bin/sh", "-lc"]
          args:
            - >-
              mlflow server \
              --host 0.0.0.0 \
              --port 5000 \
              --serve-artifacts \
              --backend-store-uri ${MLFLOW_BACKEND_STORE_URI} \
              --artifacts-destination ${MLFLOW_ARTIFACTS_DESTINATION}
          ports:
            - containerPort: 5000
          readinessProbe:
            httpGet:
              path: /
              port: 5000
            initialDelaySeconds: 10
            periodSeconds: 10
          livenessProbe:
            httpGet:
              path: /
              port: 5000
            initialDelaySeconds: 20
            periodSeconds: 20
---
apiVersion: v1
kind: Service
metadata:
  name: mlflow
  namespace: mlflow
spec:
  type: ClusterIP
  selector:
    app: mlflow
  ports:
    - name: http
      port: 5000
      targetPort: 5000
```

Apply it:

```bash
kubectl apply -f mlflow.yaml
```

### Step 6: Verify the Pods & Service

```
kubectl get pods -n mlflow -w
kubectl get svc -n mlflow
```

Port‑forward locally to access the UI/API:
```
kubectl port-forward -n mlflow svc/mlflow 5000:5000
```

Open `http://127.0.0.1:5000` in your browser. You should see the MLflow UI.


### Step 7: API Smoke Test
List experiments (should return an empty list at first):

```
curl -s -X POST http://127.0.0.1:5000/api/2.0/mlflow/experiments/search \
  -H 'Content-Type: application/json' \
  -d '{}'
```

Create an experiment:

```
curl -s -X POST http://127.0.0.1:5000/api/2.0/mlflow/experiments/create \
  -H 'Content-Type: application/json' \
  -d '{"name":"smoke"}'
```

Verify it exists:

```
curl -s -X POST http://127.0.0.1:5000/api/2.0/mlflow/experiments/search \
  -H 'Content-Type: application/json' \
  -d '{"max_results":1000}' | jq .
```

### Step 8: Verify Artifacts Reached MinIO

```
aws --endpoint-url http://minio.minio-tenant.svc.cluster.local:9000 \
    s3 ls s3://mlflow --recursive --human-readable --summarize
```

Or check using the MinIO Console. port‑forward it (adjust service/port names to your tenant) and check the `mlflow` bucket.

```
kubectl -n minio-tenant port-forward svc/my-minio-console 9001:9001
```

### Step 9 (Optional): Expose via Ingress or LoadBalancer

If you want a stable URL, add an Ingress (NGINX, ALB, etc.) or change the Service to `type: LoadBalancer`.

```
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: mlflow
  namespace: mlflow
  annotations:
    nginx.ingress.kubernetes.io/proxy-body-size: "100m"
spec:
  ingressClassName: nginx
  rules:
    - host: mlflow.example.com
      http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: mlflow
                port:
                  number: 5000
```