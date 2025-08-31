import inspect
import kfp
from kfp import kubernetes

print("=========================================")
print(f"KFP SDK Version: {kfp.__version__}")
print("=========================================")
print("Inspecting the 'use_secret_as_env' function...")

try:
    sig = inspect.signature(kubernetes.use_secret_as_env)

    print("\nSUCCESS: Found the function.")
    print(f"Signature: use_secret_as_env{sig}")

    print("\nExpected keyword arguments are:")
    for param in sig.parameters.values():
        print(f"- {param.name}")

except AttributeError:
    print("\nERROR: The function 'use_secret_as_env' does not exist in kfp.kubernetes.")
except Exception as e:
    print(f"\nAn unexpected error occurred: {e}")

print("=========================================")

exit(0)
