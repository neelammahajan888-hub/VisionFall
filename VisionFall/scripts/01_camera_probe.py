"""VisionFall - Phase 1, Script 1: find working camera indices on Windows."""
import cv2


def probe(index: int) -> bool:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DirectShow: reliable on Win 11
    ok, frame = cap.read()
    cap.release()
    return ok and frame is not None


if __name__ == "__main__":
    print("Probing camera indices 0-5 (CAP_DSHOW backend)...")
    found = []
    for i in range(6):
        ok = probe(i)
        print(f"  camera {i}: {'OK' if ok else 'no signal'}")
        if ok:
            found.append(i)
    print("Usable cameras:", found if found else "none found")
