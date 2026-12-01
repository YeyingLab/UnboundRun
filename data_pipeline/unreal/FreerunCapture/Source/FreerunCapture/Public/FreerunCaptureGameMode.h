#pragma once
#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "FreerunCaptureGameMode.generated.h"

UCLASS()
class FREERUNCAPTURE_API AFreerunCaptureGameMode : public AGameModeBase
{
    GENERATED_BODY()
public:
    virtual void StartPlay() override;
};
