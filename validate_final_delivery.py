import json
import sys

from phishing_url.final_validate import validate_final_delivery


def main() -> int:
    try:
        report = validate_final_delivery(".", render_previews=False)
    except Exception as error:
        print(json.dumps({"status": "FAIL", "error": str(error)}, indent=2))
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
