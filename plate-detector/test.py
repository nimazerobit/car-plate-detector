from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plate_recognition.detect_plates import main


if __name__ == "__main__":
    main()
