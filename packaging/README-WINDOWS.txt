Crabbots Scout {version} for Windows
=====================================

Crabbots Scout turns a match video into a scouting report: where every robot went, who played what role, the score
as the broadcast showed it, a map and a 3D replay. It runs on your own computer; videos are never uploaded. Sharing results with other teams is off until you sign in and turn it on in Settings.

Supported games: REEFSCAPE (2025) and REBUILT (2026).

You supply the match videos. The program comes with no videos, results or example matches.


WHAT YOU NEED
  - Windows 10 or 11, 64-bit.
  - An NVIDIA graphics card with a current driver (version 570 or newer) for normal speed: a match takes 12 to 20 minutes when the card is free (longer if other programs use it).
    Without one the program still runs on the processor, but many times slower (hours per match).
  - About 8 GB for the program, 2 GB for the models and 1 GB for each match you process.
  - Nothing else: the program brings everything it needs, including the engine that draws its window. It does not use
    or need Microsoft Edge, Chrome or an internet connection.
  - Internet is not needed to install or to process your own videos, and no Blue Alliance key is needed for them.
    It is only used to download a match from YouTube or to look up a match that is not in the program's own list;
    that one lookup needs a free Blue Alliance key (https://www.thebluealliance.com/account), which you give the
    program through a user environment variable named TBA_API_KEY.


INSTALL
  Run  CrabbotsScout-{version}-Installer.exe.  It is one file (about 3 GB). It first unpacks itself into a temporary
  folder (needs about 3.5 GB free there, and is removed afterwards) and then opens the installer; there is no
  administrator prompt.
  The installer asks where to keep your data (videos, results, models). The first time the program starts it copies the
  models into that folder, which takes a minute or two.

  Windows may say "Windows protected your PC" because the installer is not signed: choose "More info", then "Run anyway".

  No installer wanted? Unzip CrabbotsScout-{version}-portable.zip anywhere with room for it and start
  "Crabbots Scout.exe". The data then stays in a folder named "data" next to the program.


USE
  Start "Crabbots Scout" from the Start menu or the desktop. The Home page tells you what to do first.
  "Upload video" is the main way in: drop any FRC match video on the window, choose the year, competition and match and press
  Process. The six team numbers are read from the scoreboard in the video; if it has none, you type them.
  "Match directory" lists the matches of the supported seasons, for matches you want by event and number.
  The Guide page explains every screen.


UNINSTALL
  Settings > Apps > Crabbots Scout. Your data folder is never removed: delete it yourself if you do not need it.


FILES
  Crabbots Scout.exe       starts the program
  python\                  the program's own Python and libraries (nothing is installed into Windows)
  tools\                   ffmpeg and deno
  webview2\                the engine that draws the program's window (Microsoft WebView2 Runtime, fixed version)
  seed\                    the models, copied to your data folder once
  LICENSES-THIRD-PARTY.txt the licences of the parts this program is built from
