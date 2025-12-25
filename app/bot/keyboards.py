from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup


def escalation_kb() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="Connect to operator", callback_data="escalate")]
        ]
    )
