# Illustration Style Memory

Apply this guide to all future educational illustrations in Product_DS_Playbook.

## Visual direction

Combine the teaching structure of Chris Albon’s ML flashcards with a clean, Notion-inspired mathematical illustration style. Create original artwork rather than reproducing existing flashcards or their distinctive artwork.

- One concept per image; prioritize intuition and recall.
- Use a clear visual metaphor, diagram, or precise plot rather than paragraphs of explanation.
- Include only an essential title, a few short labels, and a key equation when useful.
- Use clean white backgrounds, charcoal typography, subtle gray borders, restrained pastel accents, and generous whitespace for mathematical illustrations.
- Simple hand-drawn accents are welcome for conceptual illustrations; avoid decorative clutter. Soft storybook watercolor may be used for non-mathematical storytelling when appropriate.
- Use conventional mathematical notation, including fractions, Greek symbols, subscripts and superscripts; never substitute programming syntax for equations.
- Mathematical accuracy is mandatory: verify axes, coordinates, curves, arrows, residuals, probability ranges, and equations. For example, fitted predictions must lie on the regression line and residuals must be vertical.

## Teaching structure

1. Identify the single concept and its core intuition.
2. Choose a visual arrangement that makes that intuition obvious.
3. Add only essential labels and a formula if necessary.
4. When useful, connect the concept to a concise Product DS example (growth coupons, experimentation, uplift, policy evaluation, or engagement).
5. Keep detailed definitions, derivations, assumptions, worked examples, and caveats in the accompanying lesson, not the image.

## Repository integration

- Save original illustration assets in the relevant chapter’s assets directory.
- Prefer SVG for precise diagrams and plots, and PNG for raster illustrations.
- Embed with an adjustable HTML width and descriptive alt text; omit fixed height to preserve aspect ratio. Example: `<img src="assets/example.svg" width="700" alt="Concept illustration">`.
- Check mathematical correctness, readability at the embedded size, and consistency with the surrounding lesson before committing.

## Quality checklist

- Can the main idea be understood at a glance?
- Is every label necessary?
- Is the mathematics correct and legible?
- Does the illustration complement rather than repeat the lesson?
- Is the artwork original and consistent with this guide?
