import os, glob, pandas as pd

# make imports resolvable
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from recsys.phase_c.fuzzy_profile import update_profile_from_sessions, reset_profile

SESS_DIR = "data/sessions"
UID = "u1"

def main():
    files = sorted(glob.glob(os.path.join(SESS_DIR, "session_*.csv")))
    if not files:
        print("No session files found.")
        return

    # start fresh if you want a clean curve
    reset_profile(UID)

    for f in files:
        try:
            df = pd.read_csv(f)
            update_profile_from_sessions(df, user_id=UID)
            print(f"[ok] trained epoch from {os.path.basename(f)}")
        except Exception as e:
            print(f"[skip] {f}: {e}")

if __name__ == "__main__":
    main()
