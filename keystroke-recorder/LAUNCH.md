# How to launch the keystroke recorder

Use **Google Chrome** (or Microsoft Edge). Safari and Firefox do not work.

## Mac

1. Open Terminal and go to the folder:
   ```bash
   cd <path-to-repo>/keystroke-recorder
   python3 -m http.server 8000
   ```
2. In Chrome, open <http://localhost:8000/>
3. When you finish, press `Ctrl+C` in Terminal.

The first time, allow Chrome to use the microphone: System Settings →
Privacy & Security → Microphone → Google Chrome.

## Windows

1. Open PowerShell and go to the folder:
   ```powershell
   cd <path-to-repo>\keystroke-recorder
   python -c "import http.server as s; s.SimpleHTTPRequestHandler.extensions_map['.js']='text/javascript'; s.test(s.SimpleHTTPRequestHandler, port=8000, bind='127.0.0.1')"
   ```
2. In Chrome or Edge, open <http://localhost:8000/>
3. When you finish, press `Ctrl+C` in PowerShell.

## Notes

* Do not open `index.html` by double-clicking it. That opens it from a
  `file://` address, where the page does not work.
* To check that everything works, open <http://localhost:8000/tests/>. It
  should say **ALL PASSED**.
