"""Generates samples/helio_pump_guide.pdf (3 pages) so page-level citations can be tested."""
import pymupdf
from pathlib import Path

pages = [
"""Helio Pump Station Operations Guide, revision 3.2

Overview. The Helio PS-9 pump station moves treated water from the Karnali reservoir to the Dhulikhel distribution tank. Normal operating pressure is 6.4 bar. The station has three pumps, designated P1, P2 and P3. Only two pumps run at a time. The third is held in standby and the roles rotate every 24 hours to even out wear.

Safety. Before entering the pump hall, operators must confirm that ventilation fan VF-2 is running. Lockout-tagout procedure LOTO-17 is mandatory before any maintenance on the motor housings. Never work alone inside the pump hall.""",
"""Alarm reference

Alarm E-4012: suction pressure low. The usual cause is a closed inlet valve or an air pocket. Action: check inlet valve IV-1 and bleed the line.

Alarm E-5107: motor winding temperature above 95 degrees Celsius. Action: switch to the standby pump and inspect the cooling fins.

Alarm E-6300: flow sensor disagreement of more than 8 percent between FS-1 and FS-2. Action: recalibrate the sensors. Do not trust either reading until this is done.

If any E-5xxx alarm repeats three times in one shift, escalate to the maintenance supervisor.""",
"""Maintenance schedule

Bearing grease: replace every 2,000 operating hours using grade NLGI-2 lithium grease. Impellers are inspected every 6 months for cavitation damage. Vibration readings above 7.1 mm/s RMS require an immediate shutdown of that pump.

Spare parts are stored in Cabinet C4, next to the control room. The annual shutdown takes place in the first week of Falgun, when water demand is lowest.""",
]
doc = pymupdf.open()
for text in pages:
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(60, 60, 535, 780), text, fontsize=11, fontname="helv")
doc.save(Path(__file__).parent / "helio_pump_guide.pdf")
print("written")
