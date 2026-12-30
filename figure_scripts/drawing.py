"""Pictures, arrows and boxes for the two schemes, in the coordinates of the figure."""
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from style import BLUE, plt

NOISY = (-1.0, 2.0)            # grey scale of noisy images


class Scheme:
    def __init__(self, width, height):
        self.figure = plt.figure(figsize=(width, height))
        self.ratio = width / height

    def picture(self, x, y, width, image, title="", limits=(0, 1), colour="k", below=False, cmap="gray_r"):
        """Image with the centre (x, y); its title is written above or below it."""
        height = width * self.ratio
        ax = self.figure.add_axes([x - width / 2, y - height / 2, width, height])
        ax.imshow(image.reshape(28, 28), cmap=cmap, vmin=limits[0], vmax=limits[1])
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set(linewidth=0.7, color=colour)
        if title:
            offset, alignment = (-height / 2 - 0.006, "top") if below else (height / 2 + 0.006, "bottom")
            self.text(x, y + offset, title, va=alignment)
        return ax

    def text(self, x, y, text, size=6.5, ha="center", va="center", **options):
        self.figure.text(x, y, text, fontsize=size, ha=ha, va=va, **options)

    def heading(self, y, text):
        self.text(0.01, y, text, size=8, ha="left", weight="bold")

    def arrow(self, start, end, colour="k", bend=0.0):
        self.figure.add_artist(FancyArrowPatch(start, end, transform=self.figure.transFigure, shrinkA=0, shrinkB=0,
                                               arrowstyle="-|>", mutation_scale=7, lw=0.8, color=colour,
                                               connectionstyle=f"arc3,rad={bend}"))

    def box(self, x, y, width, height, text=""):
        self.figure.add_artist(FancyBboxPatch((x - width / 2, y - height / 2), width, height, mutation_aspect=self.ratio,
                                              boxstyle="round,pad=0.004,rounding_size=0.012", fc="#EEF3F8", ec=BLUE,
                                              lw=0.7, transform=self.figure.transFigure))
        self.text(x, y, text)
