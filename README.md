# public_pymomapf

Python implementation of multi-objective multi-agent path finding (MOMAPF) algorithms:

- NAMOA*
- MOM*
- MO-CBS

The main purpose of the code is to illustrate and verify the algorithms and is **not optimized for performance**.

> ⚠️ This fork enhances the original repository with a benchmark runner, structured logging, and plotting utilities — useful for research experimentation and reproducibility.

---

##  Improvements in This Fork done by Rahma MARZOUGUI

The updated `run_example.py` now includes:

- Automated benchmark sweeps over map sizes and agent counts  
- Runtime, expansions, and Pareto-frontier statistics
- Export to CSV: `results_mocbs.csv`
- Plot generation:
  - `runtime_vs_agents_map{N}x{N}.png`
  - `pareto_size_vs_agents_map{N}x{N}.png`
- Original toy example preserved under `RunToyExample()`

You can easily adjust:
- Map sizes
- Number of agents
- Time limit per experiment
- Random seed

---

## How to Run

```bash
pip install -r requirements.txt
python run_example.py

Papers and websites related to this repo. Please cite the corresponding papers if you find anything in this repository helpful.

* [1] [Homepage of the original author](https://wonderren.github.io/)

* [2] [Multi-objective Conflict-based Search for Multi-agent Path Finding](https://arxiv.org/pdf/2101.03805.pdf).\
	**Zhongqiang Ren**, Sivakumar Rathinam, and Howie Choset.\
	<i>IEEE International Conference on Robotics and Automation (ICRA)</i>, 2021.\
	[[bibtex](https://wonderren.github.io/files/bibtex_ren21mocbs.txt)] 

* [3] [Subdimensional Expansion for Multi-objective Multi-agent Path Finding](https://arxiv.org/pdf/2102.01353.pdf).\
	**Zhongqiang Ren**, Sivakumar Rathinam, and Howie Choset.\
	<i>IEEE Robotics and Automation Letters (RA-L)</i>, 2021.\
	[[bibtex](https://wonderren.github.io/files/bibtex_ren21momstar.txt)] 
	
	
The code is distributed for academic and non-commercial use. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.