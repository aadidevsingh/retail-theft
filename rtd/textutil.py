"""Small OpenCV text helper shared by the CLI captions and the renderers."""
import cv2


def wrap_px(text, scale, thick, max_w):
    """Word-wrap text so every line fits max_w pixels when drawn with cv2.putText."""
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + [cur] if cur else lines
