"""How a reply would reach a user on each WhatsApp channel, for the tester view.

The browser chat can show a reply the way the real channel would deliver it, so a
tester judges what users will actually see rather than what a web page can do. It
does that by calling the channels' own code (``twilio_channel.render`` and
``split_body``, the Cloud API client's button limits), not by copying their rules:
the preview cannot drift from the delivery.

It also reports what the real channel changes. Meta rejects a text longer
than 4096 characters and an interactive message whose body is over 1024, so the
Meta sender splits a long answer; the preview shows the pieces.
"""

from __future__ import annotations

from app.channels import twilio_channel
from app.whatsapp import client
from app.whatsapp.conversation import Reply

# Cloud API limits (https://developers.facebook.com/docs/whatsapp/cloud-api/).


def meta(reply: Reply) -> dict:
    """The Cloud API messages: the pieces actually sent, the buttons, and any notes.

    Mirrors ``client.send_reply``: a long answer is split, and the buttons ride on
    the last piece.
    """
    notes: list[str] = []
    buttons = list(reply.buttons or [])
    limit = client.MAX_BUTTON_BODY if buttons else client.MAX_TEXT
    pieces = client.split_text(reply.body, limit) or [reply.body]
    if len(pieces) > 1:
        notes.append(f"sent as {len(pieces)} messages (Meta limit per message)")
    if len(buttons) > client._MAX_BUTTONS:
        notes.append(f"only the first {client._MAX_BUTTONS} buttons are sent")
    if any(len(title) > client._MAX_TITLE for _id, title in buttons):
        notes.append(f"button titles are cut to {client._MAX_TITLE} characters")
    return {
        "body": pieces[-1],
        "pieces": pieces,
        "buttons": [
            {"id": bid, "title": title[: client._MAX_TITLE]}
            for bid, title in buttons[: client._MAX_BUTTONS]
        ],
        "warnings": notes,
    }


def twilio(reply: Reply) -> dict:
    """The messages Twilio would send: numbered options, split under its limit."""
    pieces = twilio_channel.split_body(twilio_channel.render(reply))
    return {"pieces": pieces, "warnings": []}


def delivery(reply: Reply) -> dict:
    return {"meta": meta(reply), "twilio": twilio(reply)}
