"""Isolated bounded document parser. Never executes document content."""
import json
import sys
try:
    import resource
    # Bound hostile or malformed compressed files on Linux. No document is
    # written to disk; process is additionally killed on parent timeout.
    resource.setrlimit(resource.RLIMIT_AS,(210*1024*1024,210*1024*1024))
    resource.setrlimit(resource.RLIMIT_CPU,(6,8))
except (ImportError,ValueError,OSError):
    pass
from .rag import read_upload

def main():
    try:
        body=json.loads(sys.stdin.buffer.read(3_000_001))
        title,pages=read_upload(body["filename"],body["content_base64"])
        print(json.dumps({"title":title,"pages":pages},ensure_ascii=False))
    except ValueError as exc:
        print(json.dumps({"error":str(exc)}))
    except Exception:
        print(json.dumps({"error":"Unable to safely parse the document."}))
if __name__=="__main__":
    main()
