from forwarder.ai_parser import parse_signal_with_ai
from forwarder.config import get_settings
from forwarder.draft_models import DraftEntrySignal
from forwarder.draft_models import ImagePipelineResult
from forwarder.draft_models import ParseContext
from forwarder.draft_models import ParserResult
from forwarder.finalizer import finalize_parser_result
from forwarder.orchestration_policy import normalize_conditional_stop_loss_text
from forwarder.orchestration_policy import should_attempt_vision_completion


async def parse_signal_result(context: str | ParseContext) -> ParserResult:
    settings = get_settings()
    parse_context = context if isinstance(context, ParseContext) else ParseContext(text=context)
    normalized_text = normalize_conditional_stop_loss_text(parse_context.text)
    ai_result = await parse_signal_with_ai(normalized_text, reply_text=parse_context.reply_text)
    draft_payload = ai_result.get("draft_signal")
    draft_signal = DraftEntrySignal.model_validate(draft_payload) if isinstance(draft_payload, dict) else None

    should_attempt_vision = should_attempt_vision_completion(
        draft_signal=draft_signal,
        parse_context=parse_context,
        status=str(ai_result.get("status") or ""),
        message_text=normalized_text,
        settings=settings,
    )
    vision_result: ImagePipelineResult | None = None
    if should_attempt_vision:
        from forwarder.vision_pipeline import run_vision_pipeline

        vision_result = await run_vision_pipeline(parse_context, draft_signal)

    return finalize_parser_result(
        ai_result=ai_result,
        text_draft=draft_signal,
        image_result=vision_result,
        text=normalized_text,
        should_attempt_vision=should_attempt_vision,
    )
