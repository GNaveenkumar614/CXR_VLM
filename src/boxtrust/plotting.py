"""Drawing boxes on X-rays. Figures of competition images must stay private."""
from matplotlib.patches import Rectangle

READER, REPORT, DIRECT = "lime", "red", "deepskyblue"


def draw_boxes(ax, image, boxes_by_colour, title="") -> None:
    ax.imshow(image)
    for colour, boxes in boxes_by_colour.items():
        for x0, y0, x1, y1 in boxes:
            ax.add_patch(Rectangle((x0 * image.width, y0 * image.height), (x1 - x0) * image.width,
                                   (y1 - y0) * image.height, fill=False, edgecolor=colour, linewidth=2))
    ax.set_title(title, fontsize=9)
    ax.axis("off")
