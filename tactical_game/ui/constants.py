"""Every UI number lives here (Team Supporting Document, Section 7.3-7.4).

Change a value here, never inside a drawing function.
"""
# Logical drawing surface. Everything is drawn at this size, then scaled up.
LOGICAL_W, LOGICAL_H = 640, 360
FPS = 60

# The 3D world is drawn at WORLD_SCALE times the logical size (the HUD stays at 640x360), then scaled to the window.
WORLD_SCALE = 2
BOARD_N = 8
TW, TH = 48, 24          # size of the small ground-tile picture used on the HUD legend and the asset lookup

# The camera (camera.py): distance, how many logical pixels one tile is at the middle of the board, and where the
# board centre sits on the 640x360 screen (between the side panels and above the message line).
CAM_DIST = 26.0
CAM_PX_PER_TILE = 34.0
CAM_CX, CAM_CY = 320.0, 122.0
VIEW_SECONDS = 0.95      # about how long the change-view glide takes

# The interface layer (panels and text) is drawn at the window's own size, but never bigger than this many pixels per
# logical pixel (2.5 = 1600x900): above that it is enlarged a little, which costs less than drawing it bigger.
UI_MAX_SCALE = 2.5

# Layout rectangles (x, y, w, h) from Section 7.3.
RECT_TOPBAR = (0, 0, 640, 28)
RECT_LEFT = (6, 36, 118, 170)
RECT_RIGHT = (516, 36, 118, 264)
RECT_MESSAGE = (128, 270, 384, 22)
RECT_BUTTONS = (128, 298, 384, 28)

# Directions in the order N, E, S, W as (d_row, d_col).
DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))
DIR_NAMES = ("N", "E", "S", "W")

# Palette --------------------------------------------------------------
BG_TOP = (11, 15, 30)
BG_BOTTOM = (24, 33, 62)
PANEL = (17, 25, 46)
PANEL_EDGE = (62, 84, 132)
PANEL_EDGE_DIM = (38, 52, 86)
TEXT = (226, 233, 247)
TEXT_DIM = (140, 155, 186)
ACCENT = (255, 205, 90)

# Soft glass interface (canvas.py, hud.py): translucent dark-green panels, white hairlines, cream text, Fredoka font.
GLASS = (22, 34, 36, 153)               # panel fill, 60 % opaque
GLASS_EDGE = (255, 255, 255, 41)        # hairline round every panel
GLASS_SHADOW = (10, 8, 6)
GLASS_WELL = (0, 0, 0, 71)              # the dark square behind an icon, the key badge on a button
GLASS_EMPTY = (255, 255, 255, 43)       # the empty part of a bar
GLASS_TEXT = (245, 248, 240)
GLASS_DIM = (196, 210, 196)
GLASS_ACCENT = (255, 214, 110)
GLASS_RADIUS = 12

HUMAN = {"main": (70, 136, 226), "dark": (38, 86, 168), "light": (140, 190, 255), "deep": (24, 52, 108)}
AI = {"main": (222, 80, 72), "dark": (160, 48, 46), "light": (255, 150, 136), "deep": (98, 28, 30)}

GRASS_A = (96, 160, 78)
GRASS_B = (88, 150, 72)
SOIL_LEFT = (126, 90, 60)
SOIL_RIGHT = (90, 62, 44)

HL_MOVE = (90, 225, 130)
HL_ATTACK = (255, 90, 84)
HL_BURROW = (178, 120, 255)
HL_STRIKE = (255, 168, 54)
HL_DANGER = (255, 70, 70)          # red outline on friendly units inside an airstrike area
TRAIL_HUMAN = (140, 215, 255)      # last-action line, your side
TRAIL_AI = (255, 140, 120)         # last-action line, the AI's side
HL_HOVER = (255, 255, 255)
HL_SELECT = (255, 214, 84)

# Unit display data (name, HP, MOVE, attack text) -- placeholders until rules exist.
UNIT_INFO = {
    "T": ("Tank", 12, 2, "1st or 2nd cell ahead"),
    "S": ("Sniper", 5, 2, "Any enemy within 5"),
    "C": ("Scout", 8, 3, "Adjacent cell"),
    "B": ("Bomber", 6, 2, "Missile 1-2 cells, airstrike"),
    "M": ("Miner", 7, 1, "Adjacent, burrow 1-2"),
}
