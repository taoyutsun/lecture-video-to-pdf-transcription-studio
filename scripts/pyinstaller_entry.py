import sys


if __name__ == "__main__":
    if sys.argv[1:] == ["--cohere-worker"]:
        from lecture_video_to_pdf.cohere_worker import main
    else:
        from lecture_video_to_pdf.cli import main
    raise SystemExit(main())
