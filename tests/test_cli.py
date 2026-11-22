"""Automated tests for the acoustic-modem CLI."""

from acoustic_modem.cli import main
from acoustic_modem.storage import MessageStore


def test_cli_encode_and_decode_wav_roundtrip(tmp_path, capsys):
    wav_file = tmp_path / "msg.wav"
    out_txt = tmp_path / "decoded.txt"
    inbox_dir = tmp_path / "inbox"

    rc = main(
        [
            "encode-wav",
            "Hello CLI world! 🎙️",
            "--profile",
            "audible-fast",
            "-o",
            str(wav_file),
        ]
    )
    assert rc == 0
    assert wav_file.exists()

    rc = main(
        [
            "decode-wav",
            str(wav_file),
            "--profile",
            "audible-fast",
            "-o",
            str(out_txt),
            "--save-dir",
            str(inbox_dir),
        ]
    )
    assert rc == 0
    assert out_txt.read_text(encoding="utf-8") == "Hello CLI world! 🎙️"

    stored = MessageStore(inbox_dir).load_all()
    assert len(stored) == 1
    assert stored[0].text == "Hello CLI world! 🎙️"
    assert stored[0].profile == "audible-fast"

    captured = capsys.readouterr()
    assert "Hello CLI world! 🎙️" in captured.out


def test_cli_encode_wav_from_file_with_encryption(tmp_path, capsys):
    src_file = tmp_path / "secret.txt"
    src_file.write_text("Top secret file payload — Καλημέρα", encoding="utf-8")
    wav_file = tmp_path / "secret.wav"

    rc = main(
        [
            "encode-wav",
            "--file",
            str(src_file),
            "--profile",
            "audible-robust",
            "-p",
            "my-passphrase",
            "-o",
            str(wav_file),
        ]
    )
    assert rc == 0

    # Wrong passphrase returns exit code 1
    rc_bad = main(
        [
            "decode-wav",
            str(wav_file),
            "--profile",
            "audible-robust",
            "-p",
            "wrong-passphrase",
        ]
    )
    assert rc_bad == 1
    err_out = capsys.readouterr().err
    assert "Error:" in err_out

    # Correct passphrase succeeds
    rc_ok = main(
        [
            "decode-wav",
            str(wav_file),
            "--profile",
            "audible-robust",
            "-p",
            "my-passphrase",
        ]
    )
    assert rc_ok == 0
    assert "Top secret file payload — Καλημέρα" in capsys.readouterr().out


def test_cli_validation_errors_return_nonzero(tmp_path, capsys):
    # Neither text nor --file
    assert main(["encode-wav", "-o", str(tmp_path / "a.wav")]) == 1
    # Both text and --file
    f = tmp_path / "in.txt"
    f.write_text("hi", encoding="utf-8")
    assert main(["encode-wav", "hi", "--file", str(f)]) == 1
    # Missing WAV file
    assert main(["decode-wav", str(tmp_path / "missing.wav")]) == 1
    assert "Error:" in capsys.readouterr().err
