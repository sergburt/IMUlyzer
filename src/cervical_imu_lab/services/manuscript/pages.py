"""Export the same page to print RGB rasters and a vector PDF, with physical margins."""

from contextlib import contextmanager
from io import BytesIO

import numpy as np
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from .layout import DPI, MARGIN, content_box, draw_all, equalize, output_pixels, rows_of
from .omission_raster import range_row_pixels
from .style import apply_print_style


def ink_rows(rgb):
    rows = np.flatnonzero((rgb[:, :, :3].min(axis=2) < 250).any(axis=1))
    if not rows.size:
        raise ValueError("Empty manuscript figure")
    return int(rows[0]), int(rows[-1] + 1)


def pdf_bytes(writer):
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def layered_pdf(layers, width, height, offsets):
    """Embed original vector streams and font dictionaries without rewriting draw commands."""
    writer = PdfWriter()
    page = writer.add_blank_page(width, height)
    resources = DictionaryObject()
    commands = []
    for i, (layer, y) in enumerate(zip(layers, offsets, strict=True)):
        form = DecodedStreamObject()
        form.set_data(layer.get_contents().get_data())
        form.update(
            {
                NameObject("/Type"): NameObject("/XObject"),
                NameObject("/Subtype"): NameObject("/Form"),
                NameObject("/BBox"): layer.mediabox.clone(writer),
                NameObject("/Resources"): layer["/Resources"].clone(writer),
            }
        )
        name = f"/Panel{i}"
        resources[NameObject(name)] = writer._add_object(form.flate_encode())
        commands.append(f"q 1 0 0 1 0 {y:.5f} cm {name} Do Q\n")
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/XObject"): resources})
    content = DecodedStreamObject()
    content.set_data("".join(commands).encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(content)
    return pdf_bytes(writer)


def tiff_bytes(buffer):
    """Zero the optional alignment byte before the first TIFF directory."""
    with Image.open(buffer) as image:
        # libtiff can leave this padding byte unspecified when the compressed
        # strips occupy an odd number of bytes. It is outside the image data.
        end = max(offset + count for offset, count in zip(image.tag_v2[273], image.tag_v2[279], strict=True))
        buffer.seek(0)
        header = buffer.read(8)
        directory = int.from_bytes(header[4:8], "little" if header[:2] == b"II" else "big")
        if end % 2 and directory == end + 1:
            buffer.seek(end)
            buffer.write(b"\0")
        return buffer.getvalue()


def raster_formats(page):
    outputs = {}
    for ext, fmt, options in (("tiff", "TIFF", {"compression": "tiff_lzw"}), ("png", "PNG", {})):
        buffer = BytesIO()
        page.save(buffer, format=fmt, dpi=(DPI, DPI), **options)
        outputs[ext] = tiff_bytes(buffer) if ext == "tiff" else buffer.getvalue()
    return outputs


def row_artists(number, figures, rows):
    """Keep axis decorations, the colour scale, the parameter key and row headings with their content."""
    groups = [list(row) for row in rows]
    if number in (4, 10):
        groups.append([figures[-1].axes[-1]])
    for figure in figures:
        own = [group for group in groups if group[0].figure is figure]
        centres = [np.mean([(ax.bbox.y0 + ax.bbox.y1) / 2 for ax in group]) for group in own]
        own[0].extend(figure.legends)
        for text in figure.texts:
            bounds = text.get_window_extent(figure.canvas.get_renderer())
            nearest = np.argmin(np.abs(np.asarray(centres) - (bounds.y0 + bounds.y1) / 2))
            own[nearest].append(text)
    return groups


@contextmanager
def visible_row(group, groups):
    with_hidden = [
        a
        for other in groups
        if other is not group
        for a in other
        if a.figure is group[0].figure and a.get_visible()
    ]
    try:
        for artist in with_hidden:
            artist.set_visible(False)
        yield
    finally:
        for artist in with_hidden:
            artist.set_visible(True)


def pages(number, figures):
    for fig in figures:
        fig.set_dpi(DPI)
    draw_all(figures)
    rows = rows_of(number, figures)
    equalize(number, figures, rows, {ax: content_box(ax) for row in rows for ax in row})
    for fig in figures:
        apply_print_style(number, fig)
    groups = row_artists(number, figures, rows)
    pad = round(MARGIN * DPI / 25.4)
    row_gap = round(3.5 * DPI / 25.4)
    strips, layers, offsets = [], [], []
    y = pad
    trailing_pad = pad
    points_per_pixel = 72 / DPI
    for index, group in enumerate(groups):
        fig = group[0].figure
        with visible_row(group, groups):
            if number == 8 and index in (0, 1):
                image = range_row_pixels(fig, group, legend=index == 0)
            else:
                image = output_pixels(fig)
            pixels = np.asarray(image)
            occupied = np.flatnonzero(pixels.min(axis=(1, 2)) < 255)
            if not occupied.size:
                raise ValueError(f"Figure {number} has an empty print row")
            top, bottom = int(occupied[0]), int(occupied[-1]) + 1
            if index == 0:
                # Align the visible ink to the margin while retaining the faint outer antialias pixels.
                y += top - ink_rows(pixels)[0]
            if index == len(groups) - 1:
                trailing_pad += ink_rows(pixels)[1] - bottom
            strips.append((image.crop((0, top, image.width, bottom)), y))
            stream = BytesIO()
            fig.savefig(stream, format="pdf", dpi=DPI, facecolor="none")
            layer = PdfReader(stream).pages[0]
            layers.append(layer)
            offsets.append((top - y) * points_per_pixel - float(layer.mediabox.height))
            y += bottom - top + row_gap
    height = y - row_gap + trailing_pad
    page = Image.new("RGB", (strips[0][0].width, height), "white")
    for strip, pos in strips:
        page.paste(strip, (0, pos))
    outputs = raster_formats(page)
    height_pt = height * points_per_pixel
    outputs["pdf"] = layered_pdf(
        layers, float(layers[0].mediabox.width), height_pt, [height_pt + dy for dy in offsets]
    )
    return outputs, page.size
