# Design record

The site follows the `landing-page-design` skill from [elayadesign/ai-design-skills](https://github.com/elayadesign/ai-design-skills) (MIT). This file records the approved values and decisions so later changes don't drift. Check it before changing the front end.

## Brief

- **Audience:** recruiters and interviewers checking a portfolio project, and anyone who wants to test an outfit.
- **Offer:** add photos of two to six pieces; get a calibrated score and what each piece adds or takes away.
- **One primary action:** *Check your outfit* (add photos or try a real example). Every other link is secondary.
- **Proof:** real numbers only (92.5 AUC on 30,290 test outfits, 60.2% fill in the blank vs 25% chance, under 300 MB to serve). No testimonials or logos exist, so there is no testimonial section.
- **Risk reversal:** free, no sign up, photos processed in memory and never stored.
- **SEO:** indexed (evergreen portfolio page); FAQ also published as FAQPage structured data.
- **Layout:** A, classic hero plus sections, with the tool directly under the hero because the product is the demo.

## Tokens

| Kind | Values |
|---|---|
| Typeface | Manrope only (400, 500, 600). No italics, nothing above 600. |
| Text styles | Heading 1 60/60, Heading 2 48/48, Heading 3 36/40, Heading 4 30/36, Heading 5 24/32, Heading 6 20/28 (semibold); Title 1 to 5 (medium); Body 1 to 6; Button md 16/24, sm 14/20 (semibold); Caption 1 to 5. Heading 1 steps down to Heading 3 below 640px. |
| Spacing | 0, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96 px only |
| Radius | Tailwind steps: 4, 6, 8, 12, 16, 24, full. Cards 16 (rounded 2xl); inner elements follow outer minus gap when the gap is under 32 px. |
| Colour | Background #FAF7F2 (flat), surface #FFFFFF, ink #1D1B18, muted #6B645B, line #E8E1D6, accent #B4532A, good #2F7D4F, bad #B23A3A. Only gradient: hero heading text, #000000 to #666666. |
| Buttons | 8 px by 12 px padding, Button md text, fully rounded. |
| Icons | Phosphor (regular weight, web font from unpkg). |
| Motion | cubic-bezier(0.22, 1, 0.36, 1); 500 ms for layout, 300 ms for hover colour/opacity; only transform and opacity animate. Sections reveal once: rise 32 px and fade in over 700 ms. Reduced motion: opacity only. |

## Decisions

- **Kept:** the three tools, real example outfits from the Polyvore test split, instant rescoring from cached embeddings, calibrated scores, honest limitations.
- **Exception, approved:** the score ring animates `stroke-dashoffset`, not just transform/opacity, because a filling ring is the clearest way to show a score. Reduced motion turns it off.
- **Removed earlier:** news feed, pixel averaging "colour analyser", static style guides (none used the model).
- **Rejected:** testimonials (none exist), background gradients, generic feature card grids, a second typeface, spinners (skeletons instead), browser alerts.
- **Copy rules:** sentence case, no hyphens in visible text, no exclamation marks, no filler words, errors say what failed and what to do next.
