import json

from phishing_url.final_validate import build_complete_delivery


if __name__ == "__main__":
    report = build_complete_delivery(".", rebuild_presentation=True)
    print(json.dumps(report, indent=2))
