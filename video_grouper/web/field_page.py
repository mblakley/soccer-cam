"""The question "How big is the field?": its fields on "Process this game", and its
own page for a recording that is already on its way or finished."""

import html

from video_grouper.pipeline import field_setup

KINDS = {
    "11v11": "Full size (11v11)",
    "9v9": "9v9",
    "7v7": "7v7",
    "small": "Small or indoor (3v3 to 5v5)",
}

UNITS = {unit: unit.capitalize() for unit in field_setup.METERS}


def size_of(values: dict[str, str]) -> dict | None:
    """What the form says; raises :class:`field_setup.SizeError`."""
    return field_setup.size_from_form(
        values["field_length"],
        values["field_width"],
        values["field_unit"],
        values["field_kind"],
    )


def values_of(size: dict | None) -> dict[str, str]:
    """The form for a size that is known already, in the unit that gives the roundest
    numbers."""
    if not size:
        return {}
    kind = str(size.get("source")).removeprefix("prior:").removesuffix(" (chosen)")
    if kind in KINDS:
        return {"field_kind": kind}
    sides = {"field_length": float(size["length"]), "field_width": float(size["width"])}

    def uneven(unit: str) -> float:
        sizes = [side / field_setup.METERS[unit] for side in sides.values()]
        return sum(abs(size - round(size)) for size in sizes)

    unit = min(field_setup.METERS, key=uneven)
    shown = {
        name: f"{side / field_setup.METERS[unit]:.2f}".rstrip("0").rstrip(".")
        for name, side in sides.items()
    }
    return shown | {"field_unit": unit}


def size_fields(values: dict[str, str]) -> str:
    def box(name: str, label: str) -> str:
        return (
            f'<div><label class="field-label" for="{name}">{label}</label>'
            f'<input id="{name}" name="{name}" type="text" inputmode="decimal" '
            f'maxlength="10" autocomplete="off" '
            f'value="{html.escape(values.get(name, ""))}"></div>'
        )

    def choice(name: str, label: str, empty: str, options: dict[str, str]) -> str:
        picked = values.get(name, "")
        rows = f'<option value="">{empty}</option>' + "".join(
            f'<option value="{key}"{" selected" if key == picked else ""}>'
            f"{html.escape(text)}</option>"
            for key, text in options.items()
        )
        return (
            f'<div><label class="field-label" for="{name}">{label}</label>'
            f'<select id="{name}" name="{name}">{rows}</select></div>'
        )

    remember = " checked" if values.get("field_remember") else ""
    return (
        '<fieldset class="col"><legend class="field-label">How big is the field?'
        "</legend>"
        f"{choice('field_kind', 'Kind of field', 'Not sure', KINDS)}"
        '<p class="hint">If you know the length or the width, add it too. That gives a '
        "better video, most of all on a small or indoor field.</p>"
        f"{box('field_length', 'Length (optional)')}"
        f"{box('field_width', 'Width (optional)')}"
        f"{choice('field_unit', 'Measured in', 'Choose', UNITS)}"
        f'<label><input type="checkbox" name="field_remember" value="1"{remember}> '
        "Use this size for this team&rsquo;s other games at this place</label>"
        '<p class="hint">This works for home games and named places, not for '
        "&ldquo;Away&rdquo;.</p></fieldset>"
    )


WITHOUT = (
    "Without the size, Soccer-Cam treats the field as full size. On a smaller field "
    "the video can show too much or too little, or lose the ball. Once you know the "
    "size, the game has to be processed again."
)


def render_page(
    name: str,
    when: str,
    answer: dict,
    values: dict[str, str],
    *,
    finished: bool,
    error: str = "",
) -> str:
    """*finished*: saving processes the game again."""
    size = answer.get("field_size_m")
    if size:
        now = f"<p>Soccer-Cam uses {html.escape(field_setup.in_words(size))}.</p>"
    elif answer.get("without_size"):
        now = (
            "<p>No field size was set, so Soccer-Cam is treating the field as full "
            "size.</p>"
        )
    else:
        now = (
            "<p>Soccer-Cam needs the field size to follow the ball and to choose how "
            "much of the field to show.</p>"
        )
    problem = f'<p class="err" role="alert">{html.escape(error)}</p>' if error else ""
    again = (
        "<p>Soccer-Cam will process the game again with the new size and upload it if "
        "uploads are on. It won&rsquo;t have to find the ball again, so it&rsquo;s "
        "quicker than the first time.</p>"
        if finished
        else ""
    )
    save = "Save and process again" if finished else "Save"
    path = f"/recordings/{name}/field"
    without = (
        f'<form method="post" action="{path}/skip" class="col" style="margin-top: 32px"><h2>Don&rsquo;t know '
        f'the size?</h2><p>{WITHOUT}</p><div class="row"><button class="btn btn-secondary" '
        'type="submit">Go on without the size</button></div></form>'
        if not finished and not answer
        else ""
    )
    return (
        f"<p>Recorded {html.escape(when)}.</p>{now}{problem}"
        f'<form method="post" action="{path}" class="col">{size_fields(values)}{again}'
        f'<div class="row"><button class="btn" type="submit">{save}</button>'
        f'<a class="btn btn-ghost" href="/#games">Back to Status</a></div></form>{without}'
    )
