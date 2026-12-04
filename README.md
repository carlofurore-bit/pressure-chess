# Pressure Chess

A custom chess analysis engine based on Stockfish 18, paired with a Python server and a browser board. The engine extension estimates how strongly a line restricts the opponent's replies and how much flexibility it preserves for the attacking side. The interface also shows candidate lines, piece tension and potential sacrifices.

| Start here | Source |
| --- | --- |
| Browser board | [chess_app.html](chess_app.html) |
| Analysis server and ranking | [chess_server.py](chess_server.py) |
| Modified engine search | [search.cpp](stockfish/src/search.cpp), [search.h](stockfish/src/search.h) |

## Run on Windows

1. Build the bundled engine with a Stockfish-compatible MinGW/MSYS2 toolchain. From `stockfish/src`, run `make help`, then use `make -j build ARCH=<your-architecture> COMP=mingw` with an architecture supported by your CPU. The Makefile retrieves the required NNUE networks.
2. Place the resulting `stockfish.exe` next to `chess_server.py`.
3. Install the Python dependency with `python -m pip install -r requirements.txt`.
4. Run `python chess_server.py` and open [localhost:8765](http://localhost:8765). The Windows launcher, [Play Chess.bat](Play%20Chess.bat), can also start the server and open the board.

## Engine attribution

The bundled engine is based on [Stockfish 18](https://github.com/official-stockfish/Stockfish/tree/sf_18). The modified search files retain their upstream notices. See the [Stockfish license](stockfish/Copying.txt) and [contributors](stockfish/AUTHORS).
