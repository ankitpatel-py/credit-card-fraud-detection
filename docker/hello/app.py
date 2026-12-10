import platform
import sys

print("=" * 50)
print("CREDIT CARD FRAUD DETECTION")
print("Docker Environment Verification")
print("=" * 50)

print("Python:", sys.version)
print("Operating system:", platform.system())
print("Architecture:", platform.machine())

print("\nPASS: Python application running inside Docker")
