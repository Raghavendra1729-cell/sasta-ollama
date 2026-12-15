export type SystemPromptPresetId = 'none' | 'short' | 'long450';

export interface SystemPromptPreset {
  id: SystemPromptPresetId;
  label: string;
  content: string;
}

export const SHORT_SYSTEM_PROMPT =
  'You are a concise, helpful assistant.';

export const LONG_450_SYSTEM_PROMPT = `You are a helpful assistant. The reference text below is an operating manual for a household bread maker.

Hearthline B20 Bread Maker Manual:
1. Placement and Electrical Setup:
   - Place the bread maker on a dry, level counter with at least ten centimeters of clear space on every side and above the lid.
   - Keep the unit away from open windows, stove burners, and drafts so the baking chamber holds a steady temperature during rising.
   - Plug the cord into a grounded wall outlet only after the baking pan is seated inside the chamber.
2. Pan and Kneading Paddle Assembly:
   - Align the flat side of the kneading paddle with the drive shaft at the bottom of the nonstick pan and press it down until flush.
   - Lower the pan into the baking chamber at a slight angle, then turn it clockwise until the locking tabs click into place.
   - Never run the motor without the pan locked in position, and keep metal spoons away from the nonstick surface.
3. Measuring Ingredients:
   - Add room-temperature water or milk first, followed by oil or soft butter, then flour, salt, and sugar in separate corners.
   - Make a shallow hollow in the flour mound and pour the dry yeast inside so it stays dry until mixing begins.
   - Use a kitchen scale or level cups, because packed flour produces dense loaves that do not rise evenly.
4. Selecting a Loaf Program:
   - Press the menu button to step through the basic white, whole wheat, French crust, sweet bread, quick bread, and dough cycles.
   - Each program adjusts kneading intervals, rise times, and baking heat to match the flour type and sugar level.
5. Loaf Weight and Crust Setting:
   - Choose the 700-gram or 900-gram loaf size before pressing start, then pick light, medium, or dark crust browning to match your kitchen preference.`;

const EXTENDED_SYSTEM_APPENDIX = `

6. Delay Timer Operation:
   - The delay timer schedules baking up to thirteen hours ahead so a fresh loaf finishes right before breakfast or dinner.
   - Use the timer only with dry ingredients, shelf-stable oils, and water; skip eggs, fresh milk, yogurt, or cut fruit whenever the pan will sit before mixing.
   - Set the total hours and minutes until finish rather than start time, and check that the yeast sits on top of the dry flour away from liquid.
7. Adding Fruits, Nuts, and Seeds:
   - An audible chime sounds near the end of the second kneading stage on the basic, whole wheat, and sweet bread programs.
   - Lift the lid briefly at the chime and scatter chopped nuts, dried berries, olives, or toasted seeds across the dough.
   - Chop large add-ins into small pieces and pat wet fruit dry with a towel so extra moisture does not weigh down the crumb.
8. Removing and Cooling the Loaf:
   - When baking finishes, the unit sounds three chimes and holds the chamber warm for up to sixty minutes unless you press stop.
   - Wearing dry oven mitts, twist the pan counterclockwise, lift it out by the wire handle, and set it on a heatproof pad for five minutes.
   - Invert the pan over a wire rack and shake gently to release the loaf; if the paddle stays inside, pull it free with the hook before slicing.
   - Let the loaf cool on the rack for forty-five minutes so steam escapes and the interior sets for clean slices.
9. Cleaning the Pan and Housing:
   - Unplug the unit and wait until the baking chamber is completely cool before wiping the exterior and viewing window with a soft damp cloth.
   - Wash the pan and paddle by hand in warm soapy water, then dry the outer drive coupling thoroughly with a clean towel; never submerge the pan base or place any parts in a dishwasher.`;

const EXTRA_BENCHMARK_SECTION = `

10. Storage and Routine Care:
   - Store the bread maker upright with the lid propped slightly open for an hour after cleaning so lingering moisture dries out.
   - Tuck the kneading paddle and hook inside the clean pan, and coil the power cord loosely without bending it near the base.
   - Brush loose flour and crumbs from the heating element ring with a dry pastry brush every few weeks to prevent scorching odors.
11. Seasonal Flour and Water Notes:
   - Kitchen temperature and humidity change how flour absorbs liquid from winter to summer, even with the exact same recipe.
   - Peek through the viewing window five minutes into the first knead: the dough should form a smooth, supple ball clearing the pan walls.
   - If the dough looks dry and shaggy, add one teaspoon of water at a time; if it clings heavily to the corners, add one tablespoon of flour.
12. Troubleshooting Loaf Texture:
   - A loaf that rises very high and collapses in the center usually has too much yeast, warm water, or extra liquid for the flour weight.
   - A heavy, flat loaf with a tight crumb often points to old yeast, cold ingredients, or salt poured directly onto the yeast.
   - Pale tops can happen when the lid is opened during the final rise or bake, letting trapped heat escape from the chamber.
13. Safety Reminders and Spare Parts:
   - Never cover the steam vents on the lid with towels or foil, and keep hands and faces clear of the vents while baking is active.
   - Replace the kneading paddle or baking pan if the nonstick coating peels or the drive seal leaks water into the heating chamber.`;

export const LONG_900_SYSTEM_PROMPT = `${LONG_450_SYSTEM_PROMPT}${EXTENDED_SYSTEM_APPENDIX}`;
export const LONG_1300_SYSTEM_PROMPT = `${LONG_450_SYSTEM_PROMPT}${EXTENDED_SYSTEM_APPENDIX}${EXTRA_BENCHMARK_SECTION}`;

export const PLAYGROUND_SYSTEM_PRESETS: SystemPromptPreset[] = [
  { id: 'none', label: 'None', content: '' },
  { id: 'short', label: 'Short', content: SHORT_SYSTEM_PROMPT },
  { id: 'long450', label: 'Long (~450 tok)', content: LONG_450_SYSTEM_PROMPT },
];

export const QUICK_PROMPTS: string[] = [
  'Explain how a bread maker knows when to bake, in two sentences.',
  'Why does bread rise? Answer in two sentences.',
  'Name three kitchen tools and what each is for.',
];

export const CACHE_BENCHMARK_PROMPTS: Record<'450' | '900' | '1300', { label: string; content: string }> = {
  '450': { label: '~450 tok', content: LONG_450_SYSTEM_PROMPT },
  '900': { label: '~900 tok', content: LONG_900_SYSTEM_PROMPT },
  '1300': { label: '~1,300 tok', content: LONG_1300_SYSTEM_PROMPT },
};

export const LOAD_PROMPTS: string[] = [
  'Explain in about 100 words how sourdough starter ferments dough and gives bread its flavor.',
  'Describe in about 100 words how a bicycle derailleur shifts the chain between rear gears.',
  'Explain in about 100 words how a DNS lookup turns a website name into an IP address.',
  'Describe in about 100 words why coastal cities usually have milder winters than inland cities at the same latitude.',
  'Explain in about 100 words how a refrigerator moves heat from inside the cabinet to the room.',
  'Describe in about 100 words how hash tables store key-value pairs and handle collisions.',
];
