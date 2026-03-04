import os
import ssl
import subprocess
import sys

def fix_ssl_mac():
    print("Fixing SSL Certificate verification for Mac...")
    # This addresses the 'unable to get local issuer certificate' error
    if sys.platform == 'darwin':
        try:
            # Try to run the Install Certificates command that comes with Python
            app_path = f"/Applications/Python {sys.version_info.major}.{sys.version_info.minor}/Install Certificates.command"
            if os.path.exists(app_path):
                print(f"Executing: {app_path}")
                subprocess.run(["/bin/sh", app_path], check=True)
            else:
                # Fallback: Bypass SSL verification for this session
                print("Fallback: Bypassing SSL certificate verification in-session...")
                ssl._create_default_https_context = ssl._create_unverified_context
        except Exception as e:
            print(f"Bypassing SSL verification due to error: {e}")
            ssl._create_default_https_context = ssl._create_unverified_context

if __name__ == "__main__":
    fix_ssl_mac()
