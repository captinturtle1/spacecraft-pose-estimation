# KServe

**Prerequisites**
- `kubectl` CLI tool
- `helm` CLI tool
- A running Kubernetes cluster

### Step 1: Setting up Istio Ingress

The `istioctl` cli tool is required

Apply the following yaml with `istioctl install -f ingress-gw.yaml`
```
apiVersion: install.istio.io/v1alpha1
kind: IstioOperator
metadata:
  name: ingress-gw
  namespace: istio-system
spec:
  profile: empty
  components:
    ingressGateways:
    - name: istio-ingressgateway
      namespace: istio-system
      enabled: true
      k8s:
        service:
          type: LoadBalancer
```
Check that the pod is spinning up
```
kubectl get pods -n cert-manager
```
### Step 2: Setting up cert-manager

Add the Helm chart repository
```
helm repo add jetstack https://charts.jetstack.io
helm repo update
```
Add the cert-manager helm chart to the cluster
```
helm upgrade --install cert-manager jetstack/cert-manager `
  -n cert-manager --create-namespace `
  --set crds.enabled=true --wait
```

### Step 3: Setting up KServe

Add the KServe helm chart:
```
helm upgrade --install kserve oci://ghcr.io/kserve/charts/kserve --version v0.15.2 -n kserve --create-namespace --wait
```
Check for the pod:
```
kubectl get pods -n kserve
```

### Step 4: Creating the working namespace
This will be where the pods will go that are actually running the inference endpoint.

Make one of these per environment you want.

Create a new namespace:
```
kubectl create ns kserve-space-pose-dev
```

Add MiniO Creds needed to access the model file:
```
kubectl -n kserve-test create secret generic minio-s3-cred `
  --from-literal=AWS_ACCESS_KEY_ID="<MINIO_ACCESS_KEY_ID>" `
  --from-literal=AWS_SECRET_ACCESS_KEY="<MINIO_SECRET_ACCESS_KEY>"
```

Add Docker registry credentials for the private container registry:
```
$PASSWORD = aws ecr get-login-password --region us-west-2
kubectl create secret docker-registry ecr-creds `
  --docker-server=<acct>.dkr.ecr.us-west-2.amazonaws.com `
  --docker-username=AWS `
  --docker-password=$PASSWORD `
  -n kserve-test
```

Attach it to the default SA:
```
kubectl patch serviceaccount default -n kserve-test `
  --type='merge' `
  -p '{"imagePullSecrets":[{"name":"ecr-creds"}]}'
```

### Step 5: Creating the InferenceService

We will be using a custom `initContainer` instead of the default KServe `initContainer`

Save the following to a yaml file:
```
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: posemod
  namespace: kserve-test
  annotations:
    serving.kserve.io/deploymentMode: RawDeployment
spec:
  predictor:
    initContainers:
    - name: fetch-model
      image: amazon/aws-cli:2.15.33
      command: ["/bin/sh","-lc"]
      args:
      - >
        set -euo pipefail;
        mkdir -p /app/outputs/models;
        echo 'Downloading model from MinIO...';
        aws --no-verify-ssl --endpoint-url https://minio.minio-tenant.svc.cluster.local:443
        s3 cp s3://mlflow/0/df04db856fdb4ddab031195b81250477/artifacts/checkpoints/pose_mobilenetv2.pth
        /app/outputs/models/pose_mobilenetv2.pth;
        ls -lh /app/outputs/models/pose_mobilenetv2.pth;
        echo 'Model ready.'
      env:
      - name: AWS_ACCESS_KEY_ID
        valueFrom: { secretKeyRef: { name: minio-s3-cred, key: AWS_ACCESS_KEY_ID } }
      - name: AWS_SECRET_ACCESS_KEY
        valueFrom: { secretKeyRef: { name: minio-s3-cred, key: AWS_SECRET_ACCESS_KEY } }
      - name: AWS_DEFAULT_REGION
        value: us-east-1
      - name: AWS_S3_FORCE_PATH_STYLE
        value: "true"
      volumeMounts:
      - name: model-dir
        mountPath: /app/outputs/models

    containers:
    - name: kserve-container
      image: <ECR_URL>/<IMAGE_NAME>:52
      args: ["predict"]
      ports:
      - containerPort: 8000
      env:
      - name: MODEL_PATH
        value: /app/outputs/models/pose_mobilenetv2.pth
      volumeMounts:
      - name: model-dir
        mountPath: /app/outputs/models

    volumes:
    - name: model-dir
      emptyDir: {}
```

Apply it:
```
kubectl apply -f posemod-isvc.yaml
```

Check for the pod: 
```
kubectl get pods -n kserve-test -w
```

---

### Testing locally

Find the port
```
kubectl get svc posemod-predictor -n kserve-test -o jsonpath="{.spec.ports[0].port}:{.spec.ports[0].targetPort}"
```

Port-forward the service to access locally:
```
kubectl -n kserve-test port-forward svc/posemod-predictor 8000:80
```

View in browser
```
http://127.0.0.1:8000/docs
```

---
## Troubleshooting

 `AccesDenied` when trying to pull model from MiniO
 Verify from inside cluster with a throwaway AWS CLI pod
 ```
 @'
apiVersion: v1
kind: Pod
metadata: { name: s3cli-test, namespace: kserve-test }
spec:
  restartPolicy: Never
  containers:
  - name: aws
    image: amazon/aws-cli:2.15.33
    command: ["/bin/sh","-lc","sleep 3600"]
    env:
    - name: AWS_ACCESS_KEY_ID
      valueFrom: { secretKeyRef: { name: minio-s3-cred, key: AWS_ACCESS_KEY_ID } }
    - name: AWS_SECRET_ACCESS_KEY
      valueFrom: { secretKeyRef: { name: minio-s3-cred, key: AWS_SECRET_ACCESS_KEY } }
    - name: AWS_DEFAULT_REGION
      value: us-east-1
    - name: AWS_S3_FORCE_PATH_STYLE
      value: "true"
'@ | kubectl apply -f -
 ```

Wait for pod
```
kubectl wait --for=condition=Ready pod/s3cli-test -n kserve-test --timeout=120s
```

Run an exec to try and download it within the pod
```
kubectl exec -it -n kserve-test s3cli-test -- sh -lc `
  "aws --no-verify-ssl --endpoint-url https://minio.minio-tenant.svc.cluster.local:443 s3 ls s3://mlflow/0/df.../artifacts/checkpoints/"
```

If this works, then we know the credentials have the proper authorization