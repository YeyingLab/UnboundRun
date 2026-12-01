#include "FreerunCaptureGameMode.h"
#include "ParkourCapture.h"
#include "Engine/World.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

void AFreerunCaptureGameMode::StartPlay()
{
    Super::StartPlay();
    if (FParse::Param(FCommandLine::Get(), TEXT("ParkourCapture")))
    {
        GetWorld()->SpawnActor<AParkourCapture>();
    }
}
