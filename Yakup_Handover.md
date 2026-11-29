# Notes for Yakup

> Historical handover from before the integrated oval scenario. For current
> startup use `./start.sh` and [README.md](README.md); for the current task
> distribution use [Task_Handover.md](Task_Handover.md). Paths to the deleted
> straight-road stack below describe the historical implementation.


* **Increase Vehicle Size:** The vehicle currently looks like a toy car next to the lanes. We need to scale it up to the dimensions of a real car.
* **Raise Camera Position:** The camera needs to be placed higher so we can also see the other lanes when converting to the bird's-eye view. Once the first point (increasing the vehicle size) is implemented, this should naturally be resolved along with it.
* **Hold Off on Overtaking Logic:** We shouldn't implement any overtaking logic at this stage. The vehicle currently has only 2 wheels; let's upgrade it to 4 wheels. For now, we shouldn't add any steering or turning—the car should just drive slowly and straight ahead.