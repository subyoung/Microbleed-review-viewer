# Microbleed Review Viewer

A desktop tool for the second pass over a cerebral microbleed candidate list:
confirm each finding, correct where it sits, and segment it — on SWI, QSM and
SWI MIP, in physical coordinates, with everything a reader does recorded
per reader and per round.

Built with PySide6, numpy and nibabel. No GPU, no server, no cloud.

![The reading workspace](media/reading.png)

*Every image on this page is of the synthetic phantom in `examples/`, not of
anybody's scan.*

## What it is for

A candidate list from an automated or prior manual pass arrives as a
spreadsheet of RAS coordinates. Someone has to open each one, decide whether it
is a microbleed, fix the coordinate when it is real but mislocated, and outline
it. This is the tool for that loop, built around how it actually runs: in the
dataset it was written for, 69% of cases hold a single finding, so the loop is
*open case → judge one lesion → next case*, and the keyboard does all of it.

## Install and run

**No Python needed.** Download `MicrobleedReviewViewer-windows-x64.zip` from
[Releases](../../releases), unzip it anywhere, and run
`MicrobleedReviewViewer.exe`. It keeps `config.json` and, unless you point it
elsewhere, its review database in its own folder, so the whole thing travels on
a memory stick.

From source instead — Windows, Python 3.12+:

```powershell
.\install.bat                       # creates a venv outside any synced folder
copy local.example.ps1 local.ps1    # then edit it to point at your dataset
.\run_app.bat
```

`local.ps1` sets three paths — the findings workbook, the MRI folder and the
review database. The same three can be given as `MICROBLEED_SOURCE_XLSX`,
`MICROBLEED_DATA_ROOT` and `MICROBLEED_REVIEW_DB`, or chosen in the app.

Input format, with a working example file: [`examples/`](examples/README.md).

### Updating

Nothing a reader has done lives in the program's folder when reading from a
shared folder: the work is in the shared folder and in a copy under
`%LOCALAPPDATA%\MicrobleedReview`, and preferences, shortcuts and (from v1.3.0)
the list of shared folders are in `%APPDATA%\MicrobleedReview\Viewer.ini`.
Readers still on an older version can keep working on the same shared folder
meanwhile.

**Standalone version** (the zip):

1. Close the viewer. If it says work is still waiting to be sent, let it finish.
2. Rename the old folder, e.g. to `MicrobleedReviewViewer_old`.
3. Unzip the new version where the old one was, under the old name, so
   shortcuts keep working.
4. **Coming from v1.2.0 or earlier:** copy `config.json` from the old folder
   into the new one, next to `MicrobleedReviewViewer.exe`. Those versions kept
   the shared folder there; the new version reads it once on its first start
   and remembers it in your own settings. Later updates don't need this step.
5. Start the new `MicrobleedReviewViewer.exe`. Once it works, delete the old
   folder.

Unzipping straight over the old folder also works, but files the new version
no longer uses stay behind in `_internal\`; a fresh folder is cleaner and easy
to go back from. If `config.json` was left behind, nothing is lost: choose
`…` → **Add shared folder…** at the sign-in and pick the shared folder once.

**From source:** close the viewer, then `git pull` (or replace the code files)
in the same folder. `config.json` and `local.ps1` stay where they are. Run
`install.bat` again only if `requirements.txt` changed.

## Your data, not ours

Nothing about the study this was written for is compiled in. What the sheet is
called, what its columns are called, how the NIfTI files are named and which
sequences a case must have all live in `config.json` — and there is no need to
write one by hand.

Open **More ▾ → Dataset…**, expand **Format of this dataset**, and press
**Detect from the data folder**. A sequence is recognised by the *end* of its
filename, and nobody remembers their own, so the app reads a sample of case
folders and works out which endings they share. Pick one per sequence, name
them, say which are required, and the choice is written to `config.json` for
next time.

By hand, copy `config.example.json` and change what differs — anything you
leave out keeps its default, and `_comment` keys are ignored so the file can
explain itself:

```jsonc
{
  "workbook": {
    "sheet": "Findings",
    "columns": { "case_id": "subject", "ras_l": "x", "ras_p": "y", "ras_s": "z",
                 "verify": "is_bleed" }
  },
  "sequences": {
    "swi": { "label": "SWI",  "suffix": "_SWI.nii.gz",  "required": true },
    "qsm": { "label": "QSM",  "suffix": "_QSM.nii.gz",  "required": true },
    "mip": { "label": "T2*",  "suffix": "_T2star.nii.gz", "required": false }
  }
}
```

Three sequence slots, because there are three toolbar buttons and three
shortcuts; everything about each one is yours. `required: false` means a case
without it is still readable — the projection is optional by default, since it
helps you spot a lesion and takes no part in anything after that.
`segmentable: false` means no mask may be drawn on it, which is right for a
projection: it smears a microbleed along the projection direction, about seven
times on the data this was written for, so a mask drawn there would be a mask
of an artefact.

A configuration that cannot work is refused when it is loaded, with the reason
— an empty sheet name, a column that does not exist, no required sequence at
all. Every one of those otherwise produces a viewer that starts and then shows
nothing, with no clue why.

## The reading loop

1. A case opens on SWI with the finding centred at a fixed field of view in
   millimetres, so a lesion is the same size in every case and every sequence.
2. `1` `2` `3` switch sequence without losing zoom, pan or slice.
3. The wheel scrolls slices — of the view under the mouse only, so you can
   scroll off a focus to see whether it is a lesion or a vessel.
4. `Y` `N` `0` record the verdict, `Ctrl+S` saves and moves to the next finding
   — or the next case once this one is done.

Every key is rebindable, and the legend in the window always shows the live
bindings rather than a printed guess.

### Semi-automatic: one key for position, mask and verdict

**Preferences → Reading → Semi-automatic** merges the review and segment panels.
Landing on a finding nobody has outlined grows a mask there and shows it as a
cyan outline, waiting to be accepted; nothing is written until it is.

| Key | What it does |
| --- | --- |
| click (Point tool) | Propose again from exactly the voxel clicked |
| `Y` | Save the position, the mask and *yes* — as *definite* unless you chose otherwise — and move on |
| `N` | Ask how sure, what it is instead and why; save *no*, removing any mask on it |
| `,` / `.` | Lower / raise the grow sensitivity and regrow — `,` grows it larger |
| `B` | Take the proposal as your mask and correct it with the brush |
| `Del` | Drop the proposal, or clear your own mask (`Ctrl+Z` undoes it) |
| `S` | Hide or show the segmentation and the proposal together |

When a finding opens, the proposal first settles onto the focus next to the
workbook coordinate; a click is taken as meant and grows from where it landed.
`Y` refuses a proposal that never left its seed. Measured against the 241 masks
a reader finished by hand, the proposal matched to Dice ≥ 0.9 two times in
three; the third is why accepting is a key you press, not a default.

### Other sequences, for looking

**Preferences… → Sequences** adds up to two more sequences to the toolbar, on
keys 4 and 5 — MPRAGE in one click (any file ending `MPRAGE.nii.gz`), or any
other by the end of its filename. They are kept per database and per reader,
and are for looking only: nothing can be drawn, moved or added on them, and
masks are hidden on one that is not on the SWI grid. A case without the file
just shows the button struck through.

### Where it is

A reader's opinion is three things: the verdict, the comment, and where the
finding actually is. Pick the true point with the **Point** tool and press
**Move**; the source coordinate is never modified, both stay inspectable, and
the export reports how far each reader moved it. Selecting another reader's
position to look at it is not an edit and does not mark anything unsaved.

### Segmenting it

**Brush** and **Eraser** paint in millimetres, so the stamp stays round on
anisotropic voxels, and a stroke is stamped along its whole path rather than at
the points the mouse happened to report.

**Generate** grows the mask from the finding against a threshold taken from the
local background, capped inside a sphere so it cannot run away along a vessel.
**Grow stroke** starts from a scribble instead, for irregular lesions. Neither
is offered on the MIP: a projection smears a microbleed along the projection
direction — measured at about seven times on this data — so a mask drawn there
would be a mask of an artefact.

A verdict of *no* locks the segmentation tools. A mask stored against "not a
microbleed" is a contradiction that would travel into the exported table with
nothing downstream able to tell which half to believe.

### Seeing it in three dimensions

The **3D** button opens the selected mask in a window of its own: drag to turn,
wheel to zoom. Blocky by default, because the point is to see what is stored —
whether the grower slipped down a vessel, whether a stroke is one slice thick —
with a **Smooth** switch for when roundness is the question.

**In the brain** puts it back where it sits, inside a see-through head built
from whichever sequence you choose, with every other segmented finding of the
case alongside it. Lobar against deep is a statement about the pattern, and
that is hard to assemble from three slice views.

<p align="center">
  <img src="media/lesion-3d.gif" width="330" alt="The mask turning in the head">
  <img src="media/lesion-3d.png" width="330" alt="The mask on its own">
</p>

It is software-rendered: no OpenGL, because reading rooms are where remote
desktops and software rasterisers live. A 5 mm lesion is 486 faces and 2.1 ms
a frame.

## Try it without your own data

```powershell
python examples/make_demo_data.py --open
```

That writes a phantom head with a few dark spots standing in for microbleeds,
and a findings workbook pointing at them — two cases, five findings, enough to
click through the whole loop. It prints the three environment variables to set;
then `.\run_app.bat`. Nothing in it comes from a scan of anybody, which is why
the pictures above could be published.

## Multiple readers

### Reading at the same time from a shared folder

When several readers work at once, put the study in a folder on a shared drive
(a lab NAS is enough — nothing runs on it) and let everyone open that folder.
Each reader signs in with a password, works in a copy on their own PC, and sees
the others' new verdicts within about twenty seconds. No file in the shared
folder ever has more than one writer, and no SQLite file is opened on the share
itself, because SQLite over SMB is not safe with several writers.

Set it up once from an existing study (the MRI folder is copied separately):

```powershell
python tools/hub_admin.py init \\NAS\lab\MicrobleedReview `
    --from-db review.sqlite --workbook findings.xlsx `
    --data-root \\NAS\lab\MicrobleedReview\Data
```

A new set of cases needs no database at all: lay it out as
`<folder>/Data/<case>/<files>`, choose **Add shared folder…** and pick the folder
(or its `Data` folder). The viewer offers to create the database there — a
workbook, `hub.json` and `cases.json` — taking the findings of a workbook
already in the folder if you want them. Built from scratch, the workbook is
`case_list.xlsx`: one row per case, and nothing you need to open, since the
results come from **Export results…**. A case with no findings gets a
**case entry**: a row that stands for the whole scan, shown as *Whole scan · not
read yet*; give it a verdict once the whole scan is read and the case turns
green. Case folders added to `Data` later are offered at the next sign-in, and
`cases.json` records who added them, and when (or who left them out). The same
from the command line: `python tools/hub_admin.py init <folder>`.

Then each reader, on their own PC, runs the viewer (the standalone build is
enough), chooses **Use a shared folder…** in the dataset dialog and picks that
folder — once; it is remembered — or sets `MICROBLEED_HUB`. A reader without a
password sets one at their first sign-in, and it is asked every time after. The
password prevents mistakes; it is not access control, since anyone who can write
to the share can edit the files.

- **Browse read-only** opens the reader selected in the sign-in on one of their
  rounds — their progress, verdicts and masks — with nothing editable.
- **Switch…** opens another round of the reader signed in, goes back to the
  sign-in for another reader, or opens **another database**.
- The sign-in's **Database** list holds every shared folder you have opened;
  pick one to switch to it, or add and forget folders from its `…` menu. If the
  last one cannot be reached, the viewer offers this list instead of stopping.
- A reader open on one PC is read-only on any other, so two PCs never write as
  one reader; one that has gone quiet for three minutes can be taken over.
- The status bar says when the folder was last synced, and when it cannot be
  reached: work carries on locally and is sent when it comes back.

`tools/hub_admin.py` is for whoever sets the study up, from a source install:

```powershell
python tools/hub_admin.py check \\NAS\lab\MicrobleedReview    # is everything a sign-in needs there
python tools/hub_admin.py list \\NAS\lab\MicrobleedReview
python tools/hub_admin.py reset-password \\NAS\lab\MicrobleedReview "Reader Name"
python tools/hub_admin.py export \\NAS\lab\MicrobleedReview all_readers.xlsx
```

`hub.json` names the workbook and the MRI folder relative to itself, so move the
shared folder as a whole or not at all.

### Separate databases, merged afterwards

Alternatively, give each reader their own database — the dataset dialog makes
that one field — rather than sharing one SQLite file on a synced drive, where
concurrent writers lose work. Then combine:

```powershell
python merge_reviews.py --target merged.sqlite `
    --workbook findings.xlsx --data-root Data `
    --source reviews_a.sqlite --source reviews_b.sqlite `
    --export combined.xlsx
```

Merging is repeatable and never overwrites: if two databases both used round 1,
the second is renumbered so both survive.

The export has one row per finding with a column block per reader and an
agreement column, a long form with every review, one row per segmented finding
with its volume and centroid, and a pairwise agreement table (Dice, volume
ratio, centroid distance) for the findings two readers both outlined.

## Looking at a model's output

If you train a detector on this data, **More ▾ → Developer mode** adds an
**External** tab that reads segmentations produced outside the viewer. Point it
at a folder holding one subfolder per case — named with the same case
identifiers — and say where inside a case folder the files are (`.` for the
folder itself, `./models` for a subfolder):

```
results/
  CASE_0001/
    models/nnunet_prediction.nii.gz
    models/ensemble_probability.nii.gz
  CASE_0002/
    models/...
```

Cases that have output are marked `◆ N` in the queue. A binary mask and a
probability map are told apart from the data rather than the filename, and a
probability map gets a threshold that everything below it follows: the overlay,
the detection count, the volume, the comparison, the 3D view. Detections are
separated by 6-connectivity and listed largest first; clicking one centres the
three views on it. **Compare** puts the result against your own outlining in
three colours — green where you agree, yellow yours alone, purple theirs alone
— with Dice and the three counts behind it.

The folder is only ever read. A file that is not on the case's voxel grid is
refused rather than resampled, with both shapes named, because a mask quietly
resampled into place is how a lesion moves a millimetre and nobody notices.

It is off by default and hidden when off: a reader judging findings should not
be shown a detector's guesses, because seeing them first is how a reader stops
reading and starts agreeing.

## Data safety

- The source workbook is copied to a local snapshot at launch and never
  written to.
- A label file is written to a neighbour and renamed over the target, so an
  interrupted write cannot destroy the masks already in it. One file holds
  every finding of a case.
- The review database is SQLite in WAL mode; log writes go to a background
  thread with a short timeout so they can never freeze the window, while a
  reader's save keeps the full timeout because it has to be told the truth.
- The viewer warns if the database is in a synced folder.
- In a shared folder every file has one writer, every write goes to a temporary
  name and is renamed into place, and SQLite is only ever opened on a local
  copy.

## Tests

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
python -m unittest tests.test_core tests.test_desktop_app tests.test_hub
```

Like that, 139 tests run — the geometry, the region growing, the surface and
projection maths, the store, the shared folder, and the semi-automatic keys on
the phantom — and the rest are held back as needing a dataset.
Point it at a study and the whole suite runs:

```powershell
$env:TEST_SOURCE_XLSX = 'C:\studies\findings.xlsx'
$env:TEST_DATA_ROOT   = 'C:\studies\Data'
python -m unittest tests.test_core tests.test_desktop_app tests.test_hub
```

A study, not the demo phantom: several of these were written against real
acquisitions and assume things the phantom does not have — more than one case
per finding list, a full-size matrix, tissue texture for the interpolation
checks. The phantom is for driving the application, not for satisfying the
suite.

Most of these exist because something was measured: the figures quoted above
are in the suite as the thresholds it asserts.

## Building the standalone application

```powershell
python -m pip install pyinstaller
python build_exe.py
```

That writes `dist/MicrobleedReviewViewer/` and a zip beside it — about 150 MB
unpacked, 60 MB zipped, most of it Qt. PyInstaller is not in
`requirements.txt`: it is needed to make the build, never to run it.

One folder rather than one file. A single-file build unpacks itself to a
temporary directory on every launch, which for a Qt application is several
seconds each time and reads as a hang.

## Licence

MIT.
