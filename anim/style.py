"""Shared look for all Manim animations; mirrors custom.scss."""
from manim import config, ManimColor

config.background_color = ManimColor("#ffffff")
# render.sh renders at 2304 x 936: the slide area below the title, down to the slide's bottom
# edge, is 1600 x 780 slide px, plus spare width left and right that full-bleed.html crops to the
# window. 90 slide px per unit (Manim's default 8 units over the old 720 px box), so the frame is
# taller than Manim's default and widened to the pixel aspect.
BOX_HEIGHT = 780                    # defense slide px (1600 x 900 deck). This deck is 1920 x 1080 with a 936 px box: same
                                    # 2304 x 936 render and the same aspect, so the frame units stay as in the defense
config.frame_height = 8 * BOX_HEIGHT / 720
config.frame_width = config.frame_height * config.pixel_width / config.pixel_height
# Width actually on screen for a 16:9 or 16:10 window: the slide plus reveal's default
# margin (0.1), 1760 of the 1920 rendered slide pixels. Only the straight tube uses the rest.
VISIBLE_WIDTH = config.frame_height * 1600 / BOX_HEIGHT   # the slide itself; wider windows show more

TEXT = ManimColor("#3d3330")        # cottax body text
HEADING = ManimColor("#8f3e2e")     # cottax headings
ION = ManimColor("#b33528")         # thesis thumbColorI (dark red)
ELECTRON = ManimColor("#005b96")    # cottax docs blue accent
FIELD = ManimColor("#b8aca6")       # warm grey for field lines
ACCENT = ManimColor("#c8823c")      # thesis thumbColorIII (burnt orange)

FONT = "Fira Sans"

# Nuclear physics (fusion.py)
PROTON = ION                        # positively charged, like the ions
NEUTRON = ManimColor("#c9a32f")     # thesis thumbColorIV (ocher)
SHELL_D = ManimColor("#eec3b4")     # deuterium shell: light terracotta
SHELL_T = ManimColor("#f1d2a8")     # tritium shell: light burnt orange
SHELL_HE = ManimColor("#ddd3ca")    # helium shell: light warm grey
GLOW = ManimColor("#f0b860")        # fusion flash, light burnt orange

# Reactor components (reactor.py), sampled from the thesis cover's cut face (unlit mid-tones)
COIL = ManimColor("#a65e40")        # copper
COIL_SUPPORT = ELECTRON             # ring + arms + legs: the one cool colour, so it reads (author liked it)
FIRST_WALL = ManimColor("#dbc4bd")  # thin pale ring around the plasma
BLANKET = ManimColor("#e8763c")     # breeding blanket: orange
SUPPORT = ManimColor("#a39790")     # support structure: warm grey (not on the cover)
SHIELD = ManimColor("#f2c84b")      # yellow
VESSEL = ManimColor("#cfc0c4")      # vacuum vessel: lavender grey
PORT = ManimColor("#a99ca3")        # a darker grey than the vessel they belong to
