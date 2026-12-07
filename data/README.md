# Data

## BangorTalk (in this repo)

`raw/bangor/` holds the files downloaded from http://bangortalk.org.uk for the Miami, Siarad and Patagonia
corpora. `processed/bangor/` holds the files that `scripts/build_all.py` builds from them:

| File | Content |
|---|---|
| `<corpus>_cs.jsonl.gz` | code-switched utterances with word-level language tags |
| `<corpus>_mono.jsonl.gz` | monolingual utterances matched in length |
| `<corpus>_mono_pool.jsonl.gz` | all monolingual utterances |
| `<corpus>_matches.csv` | which monolingual utterance is matched to which code-switched one |

Licence: BangorTalk material is available under the GNU General Public License v3 or later
(https://www.gnu.org/licenses/gpl-3.0.html), and the raw and processed files here are redistributed under the
same licence. The site limits use to research and education. Cite Deuchar et al. (2014).

## LinCE and PingPong (not in this repo)

We found no licence that allows redistribution of LinCE. Download the Hindi-English language identification
data and the English-Hinglish translation data from https://ritual.uh.edu/lince/, as described in https://aclanthology.org/2020.lrec-1.223/ 
and PingPong from its authors' release, then arrange them as the main README describes.
