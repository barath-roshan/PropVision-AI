import asyncio
from src.services.db import async_sessionmaker, engine
from src.models.models import Property
from src.models.base import Base

async def seed():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
        
    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    async with session_maker() as db:
        prop1 = Property(
            title="Modern Downtown Loft",
            description="Beautiful exposed brick, open floor plan.",
            address="123 Loft Lane, Metro City",
            price=450000.00
        )
        prop2 = Property(
            title="Suburban Family Home",
            description="4 bedrooms, large backyard, near good schools.",
            address="456 Maple St, Suburbia",
            price=680000.00
        )
        
        db.add_all([prop1, prop2])
        await db.commit()
    print("Database seeded with sample properties!")

if __name__ == "__main__":
    asyncio.run(seed())
